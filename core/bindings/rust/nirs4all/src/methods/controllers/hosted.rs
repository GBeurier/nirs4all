//! Fitted states of the estimator controllers: a native one, or a handle of the session's
//! [`Host`](crate::methods::host::Host). The controllers above do not tell them apart.
use std::sync::atomic::AtomicBool;

use super::*;
use crate::methods::host::{
    host_session, operator_params, Host, HostAction, HostAnswer, HostCall, HostError, HostRows,
    HostTask, ReceivedSeed, HOST_ESTIMATOR_ARTIFACT_KIND, HOST_METHOD_KIND, HOST_SEED_PARAM,
    LABELLED_ROWS, TRAINED, WATCHED_TRAINING,
};
use crate::methods::{keeps_training_rows, NotGiven};

/// Whether an artifact holds the state of an estimator, native or of a host.
pub(crate) fn is_estimator_artifact(artifact: &ArtifactRef) -> bool {
    [NATIVE_ESTIMATOR_ARTIFACT_KIND, HOST_ESTIMATOR_ARTIFACT_KIND].contains(&artifact.kind.as_str())
}

/// Whether this native state is made of training rows. One that Methods cannot read counts as such.
pub(crate) fn contains_training_rows(state: &[u8]) -> bool {
    let read = || {
        let context = crate::n4m_roles::context().ok()?;
        let estimator = Estimator::from_n4me(&context, state).ok()?;
        estimator.contains_training_rows().ok()
    };
    read().unwrap_or(true)
}

/// The operator that left this state.
pub(crate) fn fitted_method_id(artifact: &ArtifactRef) -> Option<&str> {
    match &artifact.native_estimator_descriptor {
        Some(descriptor) => Some(&descriptor.method_id),
        None => artifact.plugin.as_deref(),
    }
}

/// Where a fit of the run is, for a warning.
pub(super) fn fit_place(fold: Option<&str>) -> String {
    let number = |id: &str| id.rsplit(':').next().unwrap_or(id).to_owned();
    fold.map_or("in the final model".into(), |id| {
        format!("in fold {}", number(id))
    })
}

impl HostTask {
    pub(super) fn of(task: &NodeTask, role: N4mRole) -> Self {
        Self {
            node_id: task.node_plan.node_id.to_string(),
            phase: task.phase.as_str().into(),
            variant_id: task.variant_id.as_ref().map(ToString::to_string),
            fold_id: task.fold_id.as_ref().map(ToString::to_string),
            role: Some(role.as_str()),
            seed: task.seed,
        }
    }
}

/// One host operator on one node: what each of its calls repeats.
pub(super) struct HostNode {
    host: Arc<dyn Host>,
    pub(super) info: Arc<NativeMethod>,
    params: BTreeMap<String, serde_json::Value>,
    pub(super) task: HostTask,
    seeded: AtomicBool,
    /// What the columns of its rows are, when they are not one matrix.
    pub(super) read: OnceLock<Layout>,
    /// Where the names, the groups and the metadata of its rows are.
    pub(super) labels: OnceLock<Layout>,
}

impl HostNode {
    /// None for a method of Methods.
    pub(super) fn new(
        info: &Arc<NativeMethod>,
        params: &BTreeMap<String, serde_json::Value>,
        mut task: HostTask,
    ) -> Result<Option<Arc<Self>>> {
        if info.kind.as_deref() != Some(HOST_METHOD_KIND) {
            return Ok(None);
        }
        let mut params = operator_params(params);
        if let Some(seed) = params.remove(HOST_SEED_PARAM) {
            task.seed = seed.as_u64();
        }
        // Every language takes a seed of 31 bits.
        task.seed = task.seed.map(|seed| seed % (1 << 31));
        let id = &info.method_id;
        let host = host_session()
            .and_then(|session| session.host(id))
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!("`{id}` needs the host of its language"))
            });
        let host = host?;
        Ok(Some(Arc::new(Self {
            host,
            info: Arc::clone(info),
            params,
            task,
            seeded: AtomicBool::new(false),
            read: OnceLock::new(),
            labels: OnceLock::new(),
        })))
    }

    /// The seed of this step, when its operator used it.
    pub(super) fn used_seed(&self) -> Option<u64> {
        let seeded = self.seeded.load(Ordering::SeqCst);
        self.task.seed.filter(|_| seeded)
    }

    fn call<'a>(
        &'a self,
        action: HostAction,
        handle: Option<u64>,
        mut rows: HostRows<'a>,
        state: Option<&[u8]>,
    ) -> Result<HostAnswer> {
        let id = &self.info.method_id;
        if rows.x.is_some() {
            rows.sources = self.sources(rows.sample_ids);
            // A step before this one can change the number of columns of a source.
            if let ([source], Some(x)) = (rows.sources.as_mut_slice(), rows.x) {
                if source.shape.is_none() && source.words.is_none() {
                    source.columns = x.cols;
                }
            }
            let columns = rows.sources.iter().map(|source| source.columns);
            if !rows.sources.is_empty() && rows.x.map(|x| x.cols) != Some(columns.sum()) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "`{id}` at step `{}` reads its sources apart, and other columns stand beside them: put this step before the merge",
                    self.task.node_id
                )));
            }
        }
        // Look up each mask by its own ID, then give the host the name of the original row.
        let masked = self.labels.get().and_then(|layout| layout.masked.as_ref());
        let names = masked.map(|id| vec![id.clone(); rows.sample_ids.len()]);
        let call = HostCall {
            action,
            operator: id.split_once(':').map_or(id.as_str(), |(_, name)| name),
            params: &self.params,
            task: &self.task,
            handle,
            rows: HostRows {
                sample_ids: names.as_deref().unwrap_or(rows.sample_ids),
                ..rows
            },
            state,
        };
        let HostTask {
            node_id, fold_id, ..
        } = &self.task;
        let watched = call.rows.watch.is_some();
        let answer = operator_clock(|| self.host.call(&call));
        let mut answer = answer.map_err(|error: HostError| {
            let refused = error.is_refusal();
            let message = error.message;
            let fold = fold_id.as_ref().map(|fold| format!(", fold `{fold}`"));
            let fold = fold.unwrap_or_default();
            // Each level of inner folds leaves fewer rows, and a small dataset can run out of them.
            let rows = call.rows.x.map(|x| x.rows);
            let rows = rows.filter(|_| action == HostAction::Fit && fold.contains(".inner."));
            let rows = rows.map(|rows| format!(
                ". This fit has {rows} rows: a model that learns from the predictions of others \
                 needs inner folds, and each level leaves fewer rows. With few samples, write more \
                 inner folds beside the steps, as {{\"inner_cv\": {{\"kind\": \"kfold\", \"n_splits\": 5}}}}"
            ));
            let rows = rows.unwrap_or_default();
            let failure = DagMlError::RuntimeValidation(format!(
                "`{id}` failed in {action:?} at step `{node_id}`{fold}: {message}{rows}"
            ))
            .caused_by_operator(refused.then_some(message));
            match error.pruned {
                true => failure.that_prunes(),
                false => failure,
            }
        })?;
        if watched {
            answer
                .seeded
                .push(dag_ml_core::VALIDATION_SPLIT_PARAM.into());
        }
        if let Some(model) = answer.components.clone() {
            let place = fit_place(fold_id.as_deref());
            RunNote::Components { model, place }.add();
        }
        if let Some(note) = answer.note.take() {
            RunNote::Host(note).add();
        }
        if let Some(seed) = self.task.seed.filter(|_| !answer.seeded.is_empty()) {
            self.seeded.store(true, Ordering::SeqCst);
            let seed = ReceivedSeed {
                step: node_id.clone(),
                variant_id: self.task.variant_id.clone(),
                fold_id: fold_id.clone(),
                operator: id.clone(),
                received: answer.seeded.clone(),
                seed,
            };
            // The folds are there before the run and its notes.
            match host_session().filter(|_| action == HostAction::Split) {
                Some(session) => session.note_seed(seed),
                None => RunNote::Seed(seed).add(),
            }
        }
        Ok(answer)
    }

    fn answered<T>(&self, action: HostAction, value: Option<T>) -> Result<T> {
        value.ok_or_else(|| {
            let id = &self.info.method_id;
            DagMlError::RuntimeValidation(format!(
                "the host of `{id}` gave no answer to {action:?}"
            ))
        })
    }

    /// Refuse a block that does not have one row for each of the `rows` of its call.
    fn check_rows(
        &self,
        action: HostAction,
        values: Option<&NumericMatrix>,
        rows: Option<usize>,
    ) -> Result<()> {
        let Some((values, rows)) = values.zip(rows) else {
            return Ok(());
        };
        if values.rows != rows || values.values.len() != values.rows * values.cols {
            let id = &self.info.method_id;
            return Err(DagMlError::RuntimeValidation(format!(
                "`{id}` returned {} rows for {rows} in {action:?}",
                values.rows
            )));
        }
        Ok(())
    }

    fn fitted(self: &Arc<Self>, action: HostAction, answer: HostAnswer) -> Result<Fitted> {
        Ok(Fitted::Host(HostState {
            handle: self.answered(action, answer.handle)?,
            classes: answer.classes,
            node: Arc::clone(self),
            unread: false,
            trained: answer.values,
        }))
    }

    /// `start` is the fitted state whose weights the fit starts from.
    pub(super) fn fit(
        self: &Arc<Self>,
        rows: HostRows<'_>,
        start: Option<&[u8]>,
    ) -> Result<Fitted> {
        let trained = rows.x.map(|x| x.rows);
        let id = &self.info.method_id;
        let session = host_session().filter(|_| self.info.capabilities.contains(TRAINED));
        let stored = session.and_then(|session| session.trained(id, &self.params));
        let start = stored.as_deref().or(start);
        let answer = self.call(HostAction::Fit, None, rows, start)?;
        self.check_rows(HostAction::Fit, answer.values.as_ref(), trained)?;
        self.fitted(HostAction::Fit, answer)
    }

    /// The rows of this fit that watch the training of its operator.
    pub(super) fn watching_rows(
        &self,
        layout: &Layout,
        rows: &NumericView,
    ) -> Result<Option<Vec<usize>>> {
        if !self.info.capabilities.contains(WATCHED_TRAINING) {
            return Ok(None);
        }
        let own = self.info.param(dag_ml_core::VALIDATION_SPLIT_PARAM);
        let default = own.and_then(|param| param.default.as_ref()?.as_f64());
        let share = dag_ml_core::watching_share(&self.params, default)?;
        let classifies = self.task.role == Some(N4mRole::Classifier.as_str());
        let seed = self.task.seed.unwrap_or_default() as u32;
        let watch = |share| layout.watching_rows(rows, share, classifies, seed);
        share.map(watch).transpose()
    }

    pub(super) fn load(self: &Arc<Self>, state: &[u8]) -> Result<Fitted> {
        let rows = HostRows::default();
        let answer = self.call(HostAction::Load, None, rows, Some(state))?;
        self.fitted(HostAction::Load, answer)
    }

    pub(super) fn split(&self, rows: HostRows<'_>) -> Result<Vec<dag_ml_core::SplitFoldIndices>> {
        let answer = self.call(HostAction::Split, None, rows, None)?;
        Ok(answer.folds)
    }
}

/// A fitted model that the host keeps.
pub(super) struct HostState {
    node: Arc<HostNode>,
    handle: u64,
    classes: Option<Vec<i64>>,
    /// Nothing reads the stored state, so the host does not have to export it.
    unread: bool,
    /// The rows of the fit, when the operator gives them another form than those of `transform`.
    trained: Option<NumericMatrix>,
}

impl Drop for HostState {
    fn drop(&mut self) {
        let rows = HostRows::default();
        // A worker that stopped has no handle to free.
        let _ = self
            .node
            .call(HostAction::Release, Some(self.handle), rows, None);
    }
}

impl HostState {
    /// The bytes of the fitted model.
    fn export(&self) -> Result<StateBytes> {
        if self.unread {
            return Ok(StateBytes::from(Vec::new()));
        }
        let rows = HostRows::default();
        let answer = self
            .node
            .call(HostAction::Export, Some(self.handle), rows, None)?;
        self.node.answered(HostAction::Export, answer.state)
    }

    fn block(
        &self,
        action: HostAction,
        x: &NumericMatrix,
        sample_ids: &[SampleId],
    ) -> Result<Option<NumericMatrix>> {
        let known = self.node.labels.get();
        let named = known.is_none_or(|layout| layout.is_given(NotGiven::NAMES, sample_ids));
        let labels = known.filter(|_| (self.node.info.capabilities).contains(LABELLED_ROWS));
        let rows = HostRows {
            x: Some(x),
            sample_ids,
            numbered_rows: !named,
            group_names: labels.and_then(|layout| layout.group_names(sample_ids)),
            metadata: labels.map_or_else(BTreeMap::new, |layout| layout.host_metadata(sample_ids)),
            ..HostRows::default()
        };
        let answer = self.node.call(action, Some(self.handle), rows, None)?;
        (self.node).check_rows(action, answer.values.as_ref(), Some(x.rows))?;
        Ok(answer.values)
    }

    fn required(
        &self,
        action: HostAction,
        x: &NumericMatrix,
        sample_ids: &[SampleId],
    ) -> Result<NumericMatrix> {
        let block = self.block(action, x, sample_ids)?;
        self.node.answered(action, block)
    }
}

pub(super) enum Fitted {
    Native(Estimator),
    Host(HostState),
}

impl Fitted {
    /// The state of a method that no host has: a filter, or a step with a row parameter.
    pub(super) fn native(&self) -> Result<&Estimator> {
        match self {
            Self::Native(estimator) => Ok(estimator),
            Self::Host(state) => Err(DagMlError::RuntimeValidation(format!(
                "`{}` cannot do this in the host",
                state.node.info.method_id
            ))),
        }
    }

    /// Say that nothing reads the stored state of this operator.
    pub(super) fn leave_unread(&mut self) {
        if let Self::Host(state) = self {
            state.unread = true;
        }
    }

    /// The rows of the fit, when the operator gives them another form than those of `transform`:
    /// in the order of `rows`, of which the fit read those that `taught` marks.
    pub(super) fn take_trained(
        &mut self,
        context: &Context,
        rows: &NumericView,
        taught: Option<&[bool]>,
    ) -> Result<Option<NumericMatrix>> {
        let Self::Host(state) = self else {
            return Ok(None);
        };
        let (trained, taught) = match (state.trained.take(), taught) {
            (Some(trained), Some(taught)) => (trained, taught),
            (trained, _) => return Ok(trained),
        };
        let mut every = self.transform(context, &rows.x, &rows.sample_ids)?;
        if every.cols != trained.cols {
            return Err(DagMlError::RuntimeValidation(format!(
                "a transformer gave {} columns to the rows of its fit and {} to the others",
                trained.cols, every.cols
            )));
        }
        let taught = taught.iter().enumerate().filter(|(_, taught)| **taught);
        for ((row, _), values) in taught.zip(trained.values.chunks(trained.cols.max(1))) {
            every.values.to_mut()[row * trained.cols..][..trained.cols].copy_from_slice(values);
        }
        Ok(Some(every))
    }

    /// The state that another fit of this operator can start from.
    pub(super) fn weights(&self) -> Result<StateBytes> {
        match self {
            Self::Native(_) => Err(DagMlError::RuntimeValidation(
                "a method of Methods has no `warm_start`".into(),
            )),
            Self::Host(state) => state.export(),
        }
    }

    pub(super) fn transform(
        &self,
        context: &Context,
        x: &NumericMatrix,
        sample_ids: &[SampleId],
    ) -> Result<NumericMatrix> {
        match self {
            Self::Native(estimator) => {
                let x = matrix(x)?;
                operator_clock(|| estimator.transform(context, x))
                    .map(owned)
                    .map_err(|error| rows_error("transform", error, sample_ids))
            }
            Self::Host(state) => state.required(HostAction::Transform, x, sample_ids),
        }
    }

    /// The rows that a filter keeps.
    pub(super) fn mask(
        &self,
        context: &Context,
        layout: &projection::Layout,
        rows: &NumericView,
        y: Option<&NumericMatrix>,
    ) -> Result<Vec<bool>> {
        let (x, sample_ids) = (&rows.x, &rows.sample_ids[..]);
        let state = match self {
            Self::Native(estimator) => {
                let (x, y) = (matrix(x)?, y.map(matrix).transpose()?);
                return operator_clock(|| estimator.apply_mask(context, x, y))
                    .map_err(|error| rows_error("apply_mask", error, sample_ids));
            }
            Self::Host(state) => state,
        };
        let rows = HostRows {
            x: Some(x),
            y,
            sample_ids,
            metadata: layout.host_metadata(sample_ids),
            ..HostRows::default()
        };
        let answer = state
            .node
            .call(HostAction::Mask, Some(state.handle), rows, None)?;
        let mask = state.node.answered(HostAction::Mask, answer.values)?;
        if mask.values.len() != x.rows || mask.values.iter().any(|v| *v != 0.0 && *v != 1.0) {
            let id = &state.node.info.method_id;
            return Err(DagMlError::RuntimeValidation(format!(
                "`{id}` must return one true or false for each of the {} rows",
                x.rows
            )));
        }
        Ok(mask.values.iter().map(|keep| *keep == 1.0).collect())
    }

    pub(super) fn inverse_transform(
        &self,
        context: &Context,
        x: &NumericMatrix,
    ) -> Result<NumericMatrix> {
        match self {
            Self::Native(estimator) => {
                let x = matrix(x)?;
                operator_clock(|| estimator.inverse_transform(context, x))
                    .map(owned)
                    .map_err(|error| operator_error("inverse transform of a prediction", error))
            }
            Self::Host(state) => state.required(HostAction::InverseTransform, x, &[]),
        }
    }

    pub(super) fn predict(&self, context: &Context, rows: &NumericView) -> Result<NumericMatrix> {
        match self {
            Self::Native(estimator) => {
                let x = matrix(&rows.x)?;
                operator_clock(|| estimator.predict(context, x))
                    .map(owned)
                    .map_err(|error| rows_error("predict", error, &rows.sample_ids))
            }
            Self::Host(state) => state.required(HostAction::Predict, &rows.x, &rows.sample_ids),
        }
    }

    pub(super) fn predict_labels(&self, context: &Context, rows: &NumericView) -> Result<Vec<f64>> {
        match self {
            Self::Native(estimator) => {
                let x = matrix(&rows.x)?;
                operator_clock(|| estimator.predict_labels(context, x))
                    .map(|labels| labels.into_iter().map(|label| label as f64).collect())
                    .map_err(|error| rows_error("predict_labels", error, &rows.sample_ids))
            }
            Self::Host(_) => {
                let labels = self.predict(context, rows)?;
                Ok(labels.values.into_vec())
            }
        }
    }

    /// The classes and their probabilities, for a method that has them.
    pub(super) fn predict_proba(
        &self,
        context: &Context,
        method: &NativeMethod,
        rows: &NumericView,
    ) -> Result<Option<(Option<Vec<i64>>, NumericMatrix)>> {
        let values = match self {
            Self::Native(estimator) if method.capabilities.contains("predict_proba") => {
                let x = matrix(&rows.x)?;
                let values = operator_clock(|| estimator.predict_proba(context, x))
                    .map_err(|error| rows_error("predict_proba", error, &rows.sample_ids))?;
                Some(owned(values))
            }
            Self::Native(_) => None,
            Self::Host(state) => {
                state.block(HostAction::PredictProba, &rows.x, &rows.sample_ids)?
            }
        };
        values
            .map(|values| Ok((self.classes()?, values)))
            .transpose()
    }

    /// The classes, when the operator of a host names them.
    pub(super) fn classes(&self) -> Result<Option<Vec<i64>>> {
        match self {
            Self::Native(estimator) => estimator
                .classes()
                .map(Some)
                .map_err(|error| native_error("classes", error)),
            Self::Host(state) => Ok(state.classes.clone()),
        }
    }

    /// The state without its id, its address and its controller.
    pub(super) fn export(
        &self,
        context: &Context,
        method: &NodeMethod,
        catalog: &NativeCatalog,
        owner: &ControllerId,
        scope: &str,
        fold: Option<&dag_ml_core::FoldId>,
    ) -> Result<(ArtifactRef, StateBytes)> {
        // The final model, or the model of one fold.
        let (id, scope) = match fold {
            None => (format!("artifact:n4m:{scope}:refit"), scope.to_owned()),
            Some(fold) => {
                let scope = format!("{scope}:fold:{fold}");
                (format!("artifact:n4m:{scope}"), scope)
            }
        };
        let (bytes, descriptor) = match self {
            Self::Native(estimator) => {
                // Some methods keep training rows with some of their parameters only.
                let keeps = estimator.contains_training_rows();
                let keeps = keeps.map_err(|error| native_error("training_rows", error))?;
                if keeps && !method.allow_training_rows {
                    let refused = keeps_training_rows(&method.method_id);
                    return Err(DagMlError::RuntimeValidation(refused));
                }
                let bytes = estimator
                    .to_n4me(context, method.allow_training_rows)
                    .map_err(|error| native_error("export_n4me", error))?;
                let descriptor = inspect_descriptor(catalog, owner, &bytes)?;
                (StateBytes::from(bytes), Some(descriptor))
            }
            Self::Host(state) => (state.export()?, None),
        };
        let native = descriptor.is_some();
        let (kind, folder, suffix) = match native {
            true => (NATIVE_ESTIMATOR_ARTIFACT_KIND, "methods", "n4me"),
            false => (HOST_ESTIMATOR_ARTIFACT_KIND, "host", "state"),
        };
        let artifact = ArtifactRef {
            id: ArtifactId::new(id)?,
            kind: kind.to_string(),
            controller_id: owner.clone(),
            backend: Some(ArtifactBackend::Raw),
            uri: Some(format!("{folder}/{}.{suffix}", scope.replace(':', "_"))),
            content_fingerprint: Some(bytes.sha256().to_owned()),
            size_bytes: Some(bytes.len() as u64),
            plugin: (!native).then(|| method.method_id.clone()),
            plugin_version: method.info.writer(),
            abi_major: native.then_some(METHODS_ABI_MAJOR),
            abi_min_minor: native.then_some(METHODS_N4ME_MIN_ABI_MINOR),
            native_predictor_descriptor: None,
            native_estimator_descriptor: descriptor,
        };
        artifact.validate()?;
        Ok((artifact, bytes))
    }
}
