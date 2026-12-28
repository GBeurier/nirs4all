//! The dataset of a run from files, a folder, a configuration or arrays. IO has the rules, and
//! every language sends the same request.
use serde_json::{json, Value};

/// Read a request of IO, `nirs4all_io::read_dataset::DatasetRequest`, which can have `operands`,
/// the other inputs of the steps. The answer is an item of `datasets` of [`runs`](crate::runs):
/// `dataset`, with `folds`, `repetition`, `aggregate`, `row_numbers` and `operands` when there are
/// some. The second value has the warnings.
///
/// The browser has no files: its request has `rows` and `matrices`.
pub fn read_dataset(mut request: Value) -> Result<(Value, Vec<String>), String> {
    let request_fields = request.as_object_mut();
    let given = request_fields.and_then(|fields| fields.remove("operands"));
    let wrong = |error: serde_json::Error| format!("the request of a dataset: {error}");
    #[cfg(not(target_arch = "wasm32"))]
    let made = {
        let request = serde_json::from_value(request).map_err(wrong)?;
        nirs4all_io_crate::read_dataset::read_dataset(request).map_err(|error| error.message)?
    };
    #[cfg(target_arch = "wasm32")]
    let made = {
        use nirs4all_io_core::dataset_item::{dataset_item, declared_rows, Matrix};
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Arrays {
            #[serde(default)]
            rows: serde_json::Map<String, Value>,
            matrices: Vec<Matrix>,
            #[serde(default)]
            editable: bool,
        }
        let arrays: Arrays = serde_json::from_value(request).map_err(wrong)?;
        let make = if arrays.editable {
            nirs4all_io_core::dataset_item::editable_dataset
        } else {
            dataset_item
        };
        make(declared_rows(arrays.rows, arrays.matrices)?)?
    };
    let mut item = made.item;
    if let Some(given) = given.filter(|given| !given.is_null()) {
        add_operands(&mut item, given)?;
    }
    Ok((item, made.warnings))
}

/// Put the operands of the user beside the rows of the partitions that a transfer reads.
pub fn add_operands(item: &mut Value, given: Value) -> Result<(), String> {
    let Value::Object(given) = given else {
        return Err("`operands` is an object with the inputs of the steps by name".into());
    };
    for (kind, inputs) in given {
        let place = &mut item["operands"][&kind];
        match (place.as_object_mut(), inputs) {
            (Some(read), Value::Object(inputs)) => {
                for (name, input) in inputs {
                    if read.contains_key(&name) {
                        return Err(format!("the operand `{name}` is also a partition of the dataset: rename one of them"));
                    }
                    read.insert(name, input);
                }
            }
            (_, inputs) => *place = inputs,
        }
    }
    Ok(())
}

/// What a dataset is, for a user: its name, its number of samples in each partition, its
/// sources and its targets.
pub fn summary(record: &Value) -> Value {
    let data = &record["dataset"];
    let mut partitions = serde_json::Map::new();
    for part in data["partitions"]["values"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let count = partitions.entry(part.as_str().unwrap_or_default());
        let count = count.or_insert(json!(0));
        *count = json!(count.as_u64().unwrap_or_default() + 1);
    }
    let sources = data["sources"].as_array().into_iter().flatten();
    let sources = sources
        .map(|source| json!({"name": source["name"], "columns": source["array"]["shape"][1]}));
    let metadata = data["metadata"].as_object().into_iter().flatten();
    json!({
        "name": data["name"],
        "samples": data["sample_ids"].as_array().map_or(0, Vec::len),
        "partitions": partitions,
        "sources": sources.collect::<Vec<_>>(),
        "targets": data["target_names"],
        "metadata": metadata.map(|(name, _)| name).collect::<Vec<_>>(),
    })
}

/// Run the detector of Methods with the training positions and axis of IO.
pub fn dataset_signal(info: &Value, bytes: &[u8]) -> Result<Value, String> {
    use crate::procedure_charts::{run_procedure, ProcedureChartSource};
    use nirs4all_io_core::dataset_view::{signal_request, signal_result};
    let mut request = signal_request(info);
    if request["detect"] == false {
        return Ok(request);
    }
    let decode = |e: serde_json::Error| e.to_string();
    let source = ProcedureChartSource {
        sample_ids: serde_json::from_value(request["sample_ids"].take()).map_err(decode)?,
        cols: serde_json::from_value(request["cols"].take()).map_err(decode)?,
        axis: serde_json::from_value(request["axis"].take()).map_err(decode)?,
        x: bytes
            .chunks_exact(8)
            .map(|v| f64::from_le_bytes(v.try_into().expect("binary64 width")))
            .collect(),
    };
    let operation = serde_json::from_value(request["operation"].take()).map_err(decode)?;
    let result = run_procedure(&source, &operation, "dataset:signal").map_err(|e| e.to_string())?;
    let record: Value = serde_json::from_str(&result.record_json).map_err(decode)?;
    signal_result(&record["procedure_results"][0]["outputs"])
}

// Each host keeps its matrices. The commands for a view pass only its declarations to IO.
macro_rules! view_commands {
    ($($name:ident: $kind:literal => $operation:literal),+ $(,)?) => {
        $(
            pub fn $name(mut request: Value) -> Result<Value, String> {
                let fields = request.as_object_mut().ok_or("Give a dataset view and its options")?;
                fields.insert($kind.into(), json!($operation));
                nirs4all_io_core::dataset_view::dataset_view(request)
            }
        )+

        pub(crate) fn view_command(name: &str) -> Option<fn(Value) -> Result<Value, String>> {
            match name {
                $(stringify!($name) => Some($name),)+
                "x" => Some(x),
                "x_rows" => Some(x_rows),
                "signal_type" => Some(signal_type),
                _ => None,
            }
        }
    };
}

view_commands! {
    add_metadata: "change" => "add_metadata",
    add_metadata_column: "change" => "add_metadata_column",
    add_samples: "change" => "add_samples",
    add_targets: "change" => "add_targets",
    augment_samples: "change" => "augment_samples",
    bands: "ask" => "bands",
    dataset_summary: "ask" => "summary",
    declare: "change" => "declare",
    get_tag: "ask" => "get_tag",
    metadata: "ask" => "metadata",
    metadata_numeric: "ask" => "metadata_numeric",
    rows: "ask" => "rows",
    set_folds: "change" => "set_folds",
    set_tag: "change" => "set_tag",
    update_metadata: "change" => "update_metadata",
    y: "ask" => "y",
    dataset_places: "ask" => "places",
    dataset_declared: "ask" => "declared",
    dataset_signal_info: "ask" => "signal",
}

fn spectra(matrices: &Value, positions: &Value) -> Result<Value, String> {
    let sources = matrices
        .as_array()
        .ok_or("Give the matrices of the dataset")?;
    let mut result = Vec::new();
    for row in positions.as_array().ok_or("Give the row positions")? {
        let i = row.as_u64().ok_or("Expected a row number")? as usize;
        let mut values = Vec::new();
        for source in sources {
            values.extend_from_slice(
                source[i]
                    .as_array()
                    .ok_or("Missing row in the source matrix")?,
            );
        }
        result.push(Value::Array(values));
    }
    Ok(Value::Array(result))
}

/// Selected spectra with the sources side by side.
pub fn x(mut request: Value) -> Result<Value, String> {
    let matrices = request
        .get_mut("matrices")
        .map(Value::take)
        .unwrap_or_default();
    spectra(&matrices, &rows(request)?["answer"]["position"])
}

/// Spectra in the order of the sample ids.
pub fn x_rows(mut request: Value) -> Result<Value, String> {
    let matrices = request
        .get_mut("matrices")
        .map(Value::take)
        .unwrap_or_default();
    let ids = request["options"]
        .get("sample_ids")
        .ok_or("Give sample_ids")?
        .clone();
    request["options"]["sample"] = ids;
    spectra(&matrices, &dataset_places(request)?["answer"])
}

/// The declared signal or the signal detected by Methods on the training spectra.
pub fn signal_type(mut request: Value) -> Result<Value, String> {
    let matrices = request
        .get_mut("matrices")
        .map(Value::take)
        .unwrap_or_default();
    let src = request["options"]["src"].as_u64().unwrap_or(0) as usize;
    let mut answer = dataset_signal_info(request)?;
    let info = &mut answer["answer"];
    if info["detect"] != true {
        return Ok(info["signal"].take());
    }
    let source = Value::Array(vec![matrices[src].clone()]);
    let rows = spectra(&source, &info["position"])?;
    let mut bytes = Vec::new();
    for cell in rows
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|row| row.as_array().into_iter().flatten())
    {
        bytes.extend(cell.as_f64().unwrap_or(f64::NAN).to_le_bytes());
    }
    Ok(dataset_signal(info, &bytes)?["signal"].take())
}
