///|
async fn main {
  let args = @env.args()
  if args.length() != 2 {
    raise @benchmarks.BenchmarkError::InvalidInput(
      "usage: benchmarks/summarize <records.jsonl|records.csv>",
    )
  }
  let path = args[1]
  let text = @fs.read_text(path[:])
  let records = if path.has_suffix(".csv") {
    @benchmarks.read_upstream_csv(text[:])
  } else {
    @benchmarks.read_upstream_jsonl(text[:])
  }
  let summaries = @benchmarks.summarize_imported(records[:])
  println(
    Json::array(summaries.map(summary => summary.to_upstream_json())).stringify(
      indent=2,
    ),
  )
}
