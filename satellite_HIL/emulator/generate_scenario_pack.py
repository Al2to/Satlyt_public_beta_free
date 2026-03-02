"""
Generate reusable scenario pack files from JSON templates.

Templates can either:
- generate a new OEF via services.scenario_generator.generate_oef, or
- copy an existing scenario as the template output.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from services.scenario_generator import generate_oef


HERE = Path(__file__).resolve().parent
TEMPLATE_DIR = HERE / "scenario_templates"


def load_template(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate scenario pack from template specs.")
    parser.add_argument("--templates-dir", default=str(TEMPLATE_DIR))
    parser.add_argument("--out-dir", default=str(HERE / "generated_scenarios"))
    args = parser.parse_args()

    tdir = Path(args.templates_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if not tdir.exists():
        print(f"[ERR] Templates dir does not exist: {tdir}")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for tp in sorted(tdir.glob("*.json")):
        try:
            spec = load_template(tp)
        except Exception as exc:
            print(f"[WARN] Skip invalid template {tp.name}: {exc}")
            continue

        output_name = str(spec.get("output_name") or f"{tp.stem}.json")
        output_path = out_dir / output_name
        source_scenario = spec.get("source_scenario")
        if source_scenario:
            src_path = (HERE / str(source_scenario)).resolve()
            if not src_path.exists():
                print(f"[WARN] source_scenario missing for {tp.name}: {source_scenario}")
                continue
            shutil.copyfile(src_path, output_path)
            results.append({"template": tp.name, "output": str(output_path), "mode": "copy"})
            print(f"[OK] copied {tp.name} -> {output_path.name}")
            continue

        gen = spec.get("generator", {})
        if not isinstance(gen, dict):
            print(f"[WARN] Skip template without generator/source_scenario: {tp.name}")
            continue
        try:
            generate_oef(
                out_path=str(output_path),
                sat_count=int(gen.get("sat_count", 5)),
                duration_s=int(gen.get("duration_s", 3600)),
                step_s=int(gen.get("step_s", 30)),
                altitude_km=float(gen.get("altitude_km", 550.0)),
                contact_cutoff_km=float(gen.get("contact_cutoff_km", 1500.0)),
                planes=int(gen.get("planes", 1)),
                inclination_deg=float(gen.get("inclination_deg", 53.0)),
                start_iso=gen.get("start_iso"),
            )
            results.append({"template": tp.name, "output": str(output_path), "mode": "generate"})
            print(f"[OK] generated {tp.name} -> {output_path.name}")
        except Exception as exc:
            print(f"[WARN] generation failed for {tp.name}: {exc}")

    report_path = out_dir / "scenario_pack_manifest.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote pack manifest: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

