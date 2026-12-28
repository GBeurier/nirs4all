function catalog_octave()
% Persistent public SDK and direct +n4m worker for run.py.
while true
    try, root = input('', 's'); catch, return; end
    if ~ischar(root), return; end
    r = jsondecode(fileread(fullfile(root, 'request')), 'makeValidName', false);
    file = fopen(fullfile(root,'arrays'),'rb','ieee-le');
    for j=1:numel(r.direct)
        for key={'x','probe','y','target_domain'}
            if isfield(r.direct,key{1})
                v = r.direct(j).(key{1});
                if ~isempty(v)
                    r.direct(j).(key{1}) = fread(file,fliplr(size(v)),'double').';
                end
            end
        end
    end
    if isfield(r,'source'), r.source.x = fread(file,numel(r.source.x),'double'); end
    if r.replay || isfield(r,'stack')
        r.replayValues = fread(file,Inf,'double');
    end
    fclose(file);
    timer = tic();
    try
        blocks = cell(1, numel(r.direct));
        for i = 1:numel(blocks)
            blocks{i} = direct(r, r.direct(i));
        end
        saveText(root, 'cli', nirs4all.internal.toJSON(blocks, true));
        cli = struct('status','pass');
    catch exception
        cli = struct('status','fail','reason',exception.message);
    end
    cli.elapsed_ns = round(toc(timer)*1e9);
    timer = tic();
    cold = false; prob = false;
    try
        [text,cold,prob] = sdk(root,r);
        saveText(root,'n4a',text);
        n4a = struct('status','pass');
    catch exception
        n4a = struct('status','fail','reason',exception.message);
    end
    n4a.elapsed_ns = round(toc(timer)*1e9);
    fprintf('CATALOG %s\n', jsonencode(struct('cli',cli,'n4a',n4a,'cold',cold,'prob',prob)));
    fflush(stdout);
end
end

function saveText(root,key,text)
fid = fopen(fullfile(root,key),'w');
fprintf(fid,'%s',text);
fclose(fid);
end

function [text,cold,prob] = sdk(root,r)
cold = false; prob = false; library = struct('methods_library',getenv('N4M_LIBRARY_PATH'));
if isfield(r,'operation')
    s = r.source; matrix = fullfile(root,'matrix');
    file = fopen(matrix,'wb','ieee-le'); fwrite(file,s.x,'double'); fclose(file);
    record = nirs4all.internal.toJSON(struct('sample_ids',{s.sample_ids(:).'},'cols',s.cols,'package_id','package:octave:catalog'),true);
    operation = r.operation; if ~ischar(operation), operation = nirs4all.internal.toJSON(operation,true); end
    [~,text] = nirs4all.command('procedure-charts-run', struct('matrix',matrix,'methods_library',getenv('N4M_LIBRARY_PATH'), ...
        'methods_library_sha256',getenv('N4M_EXPECTED_LIBRARY_SHA256')), [record(1:end-1) ',"operation":' operation '}']);
elseif isfield(r,'numerical')
    request = r.numerical;
    if strcmp(r.op.method_id,'diagnostics.explain.model_agnostic')
        [~,fitted] = nirs4all.command('role-fit', library, ...
            ['{"recipe":{"pipeline":["n4m:models.regularized.ridge"]},' ...
             '"sample_ids":["b0","b1","b2","b3"],"x":[[0,0],[0,1],[1,0],[1,1]],"y":[[0],[1],[2],[6]]}']);
        request = [request(1:end-2) ',"fitted":' fitted '}}'];
    end
    [~,text] = nirs4all.command('numerical-procedure-run', library, request);
else
    operands = []; args = {'save_artifacts',false};
    if isfield(r,'operands'), operands = nirs4all.internal.fromJSON(r.operands); end
    if isfield(r,'prediction_names'), args = [args {'prediction_names',r.prediction_names}]; end
    if isfield(r,'stack'), recipe = r.stack; else, recipe = r.pipeline; end
    model = nirs4all.run(recipe,nirs4all.dataset(r.dataset,[],'operands',operands),args{:});
    text = nirs4all.native_json(model);
    if r.replay || isfield(r,'stack')
        data = jsondecode(r.dataset).dataset;
        x = reshape(r.replayValues, data.sources.array.shape(2), []).';
        if ~isempty(model.blocks)
            b = cells(model.blocks);
            fitted = b{3}.fitted;
            fitted.states = cells(fitted.states);
            fitted.recipe.pipeline = cells(fitted.recipe.pipeline);
            request = struct('fitted',fitted,'x',x);
            [~,replay] = nirs4all.command('role-apply', library, request);
            if isfield(b{1},'probabilities')
                request.probabilities = true;
                [~,p] = nirs4all.command('role-apply', library, request);
                saveText(root,'prob',p);
                prob = true;
            end
        else
            replay = nirs4all.native_json(nirs4all.predict(model,x,'sample_ids',data.sample_ids));
            if isfield(r, "stack")
                bytes = uint8(nirs4all.command('stack-export-affine', library, text).n4mm);
                assert(isequal(char(reshape(bytes(1:4),1,4)), "N4MM"));
            end
        end
        saveText(root,'cold',replay);
        cold = true;
    end
end
end

function v = cells(v)
if ~iscell(v), v = num2cell(v); end
end

function value = rows(x)
value = mat2cell(x,ones(size(x,1),1),size(x,2));
if size(x,2)==1, value = num2cell(value); end
end

function out = direct(r,d)
if isfield(r,'op'), out = numerical(r.op,d); return; end
if isfield(r,'bases'), out = stack(r.bases,d); return; end
x = d.x; probe = d.probe;
aux = struct();
for key = {'labels','axis','sample_weight','groups','fold_ids','feature_groups','external_parameter'}
    if isfield(d,key{1}), aux.(key{1}) = d.(key{1}); end
end
if isfield(d,'blocks'), aux.block_sizes = d.blocks; end
if isfield(d,'target_domain'), aux.X_target = d.target_domain; end
if isfield(d,'draws'), aux.draws = rows(d.draws); end
steps = cells(r.steps);
for i=1:numel(steps)
    s = steps{i}; role = s.role; y = [];
    if i>1, aux = struct(); end
    if d.first_uses_y || i>1, y = reshape(d.y,[],size(x,1)).'; end
    if strcmp(role,'classifier'), aux.labels = d.y; y = []; end
    if strcmp(role,'procedure')
        entries = n4m.procedure(s.method_id,x,s.params,[],y,aux,'typed');
        out = cells(entries);
        for j=1:numel(out)
            e = out{j};
            if strcmp(e.kind,'double_matrix')
                e.rows = size(e.value,1); e.cols = size(e.value,2);
                v = num2cell(e.value);
                v(isnan(e.value)) = {'NaN'};
                e.value = mat2cell(v,ones(size(v,1),1),size(v,2));
            elseif strcmp(e.kind,'scalar')
                if isnan(e.value), e.value = 'NaN'; end
            else
                e.value = cells(e.value);
            end
            out{j}=e;
        end
        return
    elseif strcmp(role,'splitter')
        a = n4m.procedure(s.method_id,x,s.params,[],y,aux);
        out = cell(1,numel(a.folds));
        for j=1:numel(out)
            f = a.folds(j);
            out{j} = struct('train_sample_ids',{d.train_ids(f.train+1)}, ...
                            'validation_sample_ids',{d.train_ids(f.test+1)});
        end
        return
    elseif strcmp(role,'augmenter')
        if ~isempty(y), s.params.return_lineage = true; end
        a = n4m.procedure(s.method_id,x,s.params,[],y,aux);
        out = struct('values',{rows(a.X)});
        if ~isempty(y)
            out.targets = rows(a.Y);
            out.partner_indices = a.partner_indices;
            out.primary_weights = a.primary_weights;
        end
        return
    end
    pipeline = {struct('method_id',s.method_id,'params',s.params)};
    % A dual-role step in terminal position is a regressor in RolePipeline.
    % Read the transform before the terminal learner on the same fit rows.
    if r.dual && strcmp(role,'transformer')
        pipeline{2} = struct('method_id','models.regularized.ridge');
    end
    model = n4m.RolePipeline(pipeline);
    model.fit(x,y,aux);
    if strcmp(role,'sample_filter')
        out = struct('sample_ids',{d.train_ids},'keep',logical(model.fitKeepMask()));
    elseif any(strcmp(role,{'transformer','selector'}))
        x = model.transform(x);
        probe = model.transform(probe);
        out = struct('sample_ids',{d.train_ids},'values',{rows(x)}, ...
          'validation',struct('sample_ids',{d.sample_ids},'values',{rows(probe)}));
        if strcmp(role,'selector')
            idx = sort(model.stepFitResult(0).selected_indices);
            out.feature_ids = arrayfun(@(k) sprintf('f%d',k),idx,'UniformOutput',false);
        end
    else
        out = struct('sample_ids',{d.sample_ids},'values',{rows(model.predict(probe))});
        if strcmp(role,'classifier') && isfield(r,'prediction_names')
            out.classes = model.classes();
            out.probabilities = rows(model.predict_proba(probe));
        end
    end
    model.close();
end
end

function out = stack(bases,d)
n = size(d.x,1);
held = NaN(n,numel(bases)); full = NaN(size(d.probe,1),numel(bases));
inner = cell(1,2);
for fold=0:2
    valid = mod(0:n-1,2)==fold; fit = ~valid;
    if fold<2
        inner{fold+1} = struct('train',{d.train_ids(fit)},'validation',{d.train_ids(valid)});
    end
    for j=1:numel(bases)
        model = n4m.RolePipeline({struct('method_id',bases(j).method_id,'params',bases(j).params)});
        model.fit(d.x(fit,:),d.y(fit),struct('fold_ids',d.fold_ids(fit)));
        if fold<2, held(valid,j) = model.predict(d.x(valid,:));
        else, full(:,j) = model.predict(d.probe); end
        model.close();
    end
end
model = n4m.RolePipeline({struct('method_id','models.regularized.ridge', ...
    'params',struct('alpha',.25,'scale_x',true))});
model.fit(held,d.y);
out = struct('inner',{inner},'sample_ids',{d.sample_ids},'base_oof',held, ...
    'base_predictions',full,'values',{rows(model.predict(full))});
if isequal(d.sample_ids,d.train_ids), out.meta_training_predictions = rows(model.predict(held)); end
model.close();
end

function out = numerical(op,d)
x = d.x; bg = [0 0;0 1;1 0;1 1]; target = [0;1;2;6];
switch op.method_id
    case 'diagnostics.explain.linear_shap'
        out = n4m.linear_shap(x,[2;-3],[.5 .5],1,[0 0]);
    case 'diagnostics.explain.tree_shap'
        tree = op.ensemble; tree.default_left = logical(tree.default_left);
        out = n4m.tree_shap(x,tree);
    case 'diagnostics.explain.model_agnostic'
        model = n4m.RolePipeline({struct('method_id','models.regularized.ridge')});
        model.fit(bg,target);
        out = n4m.model_agnostic_shap(x,bg,@(batch) model.predict(batch), ...
            struct('n_permutations',5,'max_batch_rows',7,'seed',93));
        model.close();
    case 'diagnostics.preflight_qualification'
        out = n4m.preflight_nearest_neighbors(x,bg,2);
        out.indices = reshape(out.indices.',1,[]);
        out.reference_ids = {'b0','b1','b2','b3'};
    case 'model_selection.fanova'
        out = n4m.fanova(x,d.y,[0 2],[0 1;0 1],bg,target, ...
            struct('num_trees',12,'seed',bitshift(uint64(1),53)+uint64(1)));
        pairs = reshape(permute(out.pair_effects,[2 1 3]),[],2);
        out.pair_effects = rows(pairs);
        for j=1:numel(out.pair_effects)
            if all(isnan(out.pair_effects{j})), out.pair_effects{j} = {'NaN' 'NaN'}; end
        end
    case 'model_selection.mixed_effects'
        groups = reshape(int64(d.group_offsets),2,[]).';
        groups(:,1) = groups(:,1) + bitshift(int64(1),53);
        out = n4m.mixed_effects(x,d.y,groups,struct('reml',op.reml));
        out.covariance = rows(out.covariance);
    otherwise
        error('Unknown numerical fixture');
end
if isfield(out,'attributions')
    out.n_groups = size(out.attributions,2);
    out.attributions = reshape(out.attributions.',1,[]);
    out.predictions = rows(out.predictions);
    out.expected = rows(out.expected);
    if isfield(out,'std_error'), out.std_error = reshape(out.std_error.',1,[]); end
end
end
