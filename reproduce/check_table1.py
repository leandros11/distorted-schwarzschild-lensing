"""Compare the 15 archived Table 1 quadratures with 50-decimal references."""
import json
from pathlib import Path

from reproduce import EquatorialMetric, M, mp


def main():
    data = Path(__file__).resolve().parents[1] / "lp/data/quadrature_checks.json"
    rows = [r for r in json.loads(data.read_text()) if r["tol"] == 2e-11]
    assert len(rows) == 15
    maxima = {"phi": 0., "time": 0.}
    with mp.workdps(50):
        for r in rows:
            metric = EquatorialMetric(str(r["alpha"]))
            # L is the recorded double-precision launch impact parameter (E=1).
            eps = M(r["L"])/metric.dc - 1
            for kind, ray, difference in (("phi", "phi", "dPhi"), ("time", "T", "dT")):
                original = M(r[ray]) - M(r[difference])
                reference = metric.total((5, 5), eps, kind)
                maxima[kind] = max(maxima[kind], float(abs(original-reference)))
    print("Largest changes in the quadrature references:", maxima)
    assert max(maxima.values()) < 1e-11


if __name__ == "__main__":
    main()
