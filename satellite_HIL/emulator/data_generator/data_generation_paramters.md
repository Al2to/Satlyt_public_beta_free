
For less congested load:
python offline_generate_resource_routing.py `
  --oef contacts_5sat_sameplane_1500km.json `
  --out debug_lean.csv.gz `
  --episodes 5 `
  --packets-per-tick 15 `
  --base-pkts-per-tick 20 `
  --compute-queue-limit 1000 `
  --burst-prob 0.0 `
  --k-neg 1


For a bit stress load:
python offline_generate_resource_routing.py `
  --oef contacts_5sat_sameplane_1500km.json `
  --out stress_lean.csv.gz `
  --episodes 10 `
  --packets-per-tick 40 `
  --base-pkts-per-tick 10 `
  --compute-queue-limit 200 `
  --burst-prob 0.05 `
  --k-neg 1
