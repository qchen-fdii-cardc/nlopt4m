///|
/// A summary of comparable imported records and their shared metadata.
#derive(Debug)
pub(all) struct ImportedSummary {
  representative : ImportedRun
  summary : Summary
}

///|
/// Group imported records by run configuration and environment. The
/// upstream schema cannot distinguish alternate initialization streams.
pub fn summarize_imported(
  records : ArrayView[ImportedRun],
) -> Array[ImportedSummary] raise BenchmarkError {
  let groups : Array[Array[ImportedRun]] = []
  for run in records {
    let mut group_index = -1
    for i in 0..<groups.length() {
      let first = groups[i][0]
      if first.environment == run.environment &&
        comparable_runs(first.record, run.record) {
        group_index = i
        break
      }
    }
    if group_index < 0 {
      groups.push([run])
    } else {
      groups[group_index].push(run)
    }
  }
  let summaries : Array[ImportedSummary] = []
  for group in groups {
    let runs = group.map(run => run.record)
    summaries.push({ representative: group[0], summary: summarize(runs[:]), })
  }
  summaries
}

///|
/// Serialize an imported summary in nlopt4r's summary schema.
pub fn ImportedSummary::to_upstream_json(self : ImportedSummary) -> Json {
  let record = self.representative.record
  guard @json.to_json(self.summary) is Object(fields) else {
    abort("benchmark summary must serialize as an object")
  }
  fields["problem"] = Json::string(record.problem.id())
  fields["algorithm"] = Json::string(record.algorithm.id())
  fields["dimension"] = @json.to_json(record.dimension)
  fields["budget"] = @json.to_json(record.budget)
  fields["target_value"] = @json.to_json(record.target_value)
  fields["environment"] = @json.to_json(self.representative.environment)
  fields["derivative_mode"] = Json::string(record.derivative_mode)
  fields["transformation"] = match record.transformation {
    None => Json::null()
    Some(t) => {
      guard @json.to_json(t) is Object(transformation) else {
        abort("transformation must serialize as an object")
      }
      transformation["seed"] = Json::number(
        t.seed.to_double(),
        repr=t.seed.to_string(),
      )
      Json::object(transformation)
    }
  }
  fields["noise"] = match record.noise {
    None => Json::null()
    Some(noise) => {
      let distribution = match noise.distribution {
        Gaussian => "gaussian"
        Uniform => "uniform"
        Laplace => "laplace"
      }
      Json::object({
        "version": Json::number(1.0),
        "distribution": Json::string(distribution),
        "standard_deviation": @json.to_json(noise.standard_deviation),
        "seed": Json::number(
          noise.seed.to_double(),
          repr=noise.seed.to_string(),
        ),
      })
    }
  }
  if !fields.contains("ert_evaluations") {
    fields["ert_evaluations"] = Json::null()
  }
  if !fields.contains("ert_seconds") {
    fields["ert_seconds"] = Json::null()
  }
  Json::object(fields)
}
