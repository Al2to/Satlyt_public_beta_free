# STK Offline Data Generation Presets

## Smaller/faster dataset (recommended for iteration)
python offline_generate_resource_routing_stk.py `
  --stk .\PySTK\stk_all_pairs_trace.json `
  --out offline_resource_routing_stk_small.csv.gz `
  --episodes 20 `
  --packets-per-tick 20 `
  --max-hops 6 `
  --k-neg 1 `
  --tick-step 5 `
  --log-every 200

## Full dataset (default scale, slower)
python offline_generate_resource_routing_stk.py `
  --stk .\PySTK\stk_all_pairs_trace.json `
  --out offline_resource_routing_stk.csv.gz `
  --episodes 80 `
  --packets-per-tick 50 `
  --max-hops 10 `
  --k-neg 1 `
  --tick-step 1 `
  --log-every 200

## Oracle teacher dataset (lookahead + nonlinear penalties)
python offline_generate_resource_routing_stk_oracle.py `
  --stk .\PySTK\stk_all_pairs_trace.json `
  --out offline_resource_routing_stk_oracle.csv.gz `
  --episodes 40 `
  --packets-per-tick 30 `
  --max-hops 10 `
  --k-neg 1 `
  --tick-step 5 `
  --log-every 200


python offline_generate_resource_routing_stk_delay.py --stk .\PySTK\stk_all_pairs_trace.json --out offline_resource_routing_stk_delay.csv.gz
python offline_generate_resource_routing_stk_delivery.py --stk .\PySTK\stk_all_pairs_trace.json --out offline_resource_routing_stk_delivery.csv.gz
python offline_generate_resource_routing_stk_resource.py --stk .\PySTK\stk_all_pairs_trace.json --out offline_resource_routing_stk_resource.csv.gz

