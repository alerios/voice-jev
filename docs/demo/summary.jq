# One line per answer from decide-smoke's JSON output.
def pct: . * 100 | round | tostring + "%";
to_entries[] | .key as $k | .value as $a |
  if $a.type == "choice" then "\($k): \($a.choice) (\($a.probabilities[$a.choice] | pct))"
  elif $a.type == "noul" then "\($k): yes \($a.noul | pct)"
  elif $a.type == "score" then
    ($a.probabilities | to_entries | max_by(.value)) as $top
    | "\($k): \($a.legend[$top.key]) (\($top.value | pct)), score \($a.score * 100 | round / 100)"
  else "\($k): \($a.type)" end
