"""Smoke test for the triage scripts. Takes a few seconds; no training, nothing in data/ changes.

Run from the project root:  .venv\\Scripts\\python tests\\test_triage.py

The photos are copied from data/extracted/ into a temporary folder. They are not stored in
Git because the dataset's licence is not known yet. Without the data or best.onnx, the
tests that need them are reported as skipped.
"""
import base64
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import infer_damage as base                  # noqa: E402
import make_review_sheets as sheets          # noqa: E402
import audit_triage as audit                 # noqa: E402

PHOTOS = ROOT / "data/extracted/crack_hole_normal/images"
CRACK = PHOTOS / "train/54476138247.png"     # the v1 model finds a crack here
HOLE = PHOTOS / "train/5269210.png"          # ... a hole here
NOTHING = PHOTOS / "test/00016.jpg"          # ... and nothing here (plain concrete)
HAVE_DATA = base.MODEL_PATH.is_file() and all(p.is_file() for p in (CRACK, HOLE, NOTHING))


def on_canvas(src, width, height):
    """Put a photo on a plain canvas with the shape of a phone photo."""
    img = base.read_image(src)
    scale = min(width / img.shape[1], height / img.shape[0])
    img = cv2.resize(img, None, fx=scale, fy=scale)
    img = img[:height, :width]
    canvas = np.full((height, width, 3), np.median(img), np.uint8)
    y, x = (height - img.shape[0]) // 2, (width - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    return canvas


def save(img, path):
    cv2.imencode(path.suffix, img)[1].tofile(path)


def run(script, *args):
    env = dict(os.environ, PYTHONUTF8="1")
    return subprocess.run([sys.executable, "-B", str(SCRIPTS / script), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", env=env, cwd=ROOT)


def rows_of(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class TempFolder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.log = self.dir / "out/triage_log.csv"

    def expect(self, code, result):
        self.assertEqual(result.returncode, code, result.stdout[-1500:] + result.stderr[-1500:])


@unittest.skipUnless(HAVE_DATA, "needs best.onnx and data/extracted/crack_hole_normal")
class EndToEnd(TempFolder):
    def setUp(self):
        super().setUp()
        self.photos = self.dir / "photos"
        self.photos.mkdir()
        (self.photos / "ስንጥቅ crack.png").write_bytes(CRACK.read_bytes())
        (self.photos / "hole.png").write_bytes(HOLE.read_bytes())
        (self.photos / "nothing.jpg").write_bytes(NOTHING.read_bytes())
        save(on_canvas(HOLE, 1536, 2048), self.photos / "phone_portrait.jpg")
        save(on_canvas(HOLE, 2048, 1536), self.photos / "phone_landscape.jpg")

    def test_batch_resume_and_sheets(self):
        first = run("infer_damage.py", self.photos, "--log", self.log)
        self.expect(0, first)
        out = json.loads(first.stdout)
        self.assertEqual((out["processed"], out["skipped"], out["failed"]), (5, 0, []))

        rows = {Path(r["image_path"]).name: r for r in rows_of(self.log)}
        self.assertEqual(len(rows), 5)
        self.assertEqual(list(rows["hole.png"]), base.LOG_FIELDS)
        self.assertEqual(rows["ስንጥቅ crack.png"]["has_crack"], "True")
        self.assertEqual(rows["hole.png"]["has_hole"], "True")
        self.assertEqual(rows["nothing.jpg"]["triage_bucket"], "no_detection")
        self.assertEqual(rows["nothing.jpg"]["max_confidence"], "")
        for name, size in (("phone_portrait.jpg", ("1536", "2048")),
                           ("phone_landscape.jpg", ("2048", "1536"))):
            self.assertEqual((rows[name]["width"], rows[name]["height"]), size)
            self.assertEqual(rows[name]["has_hole"], "True", name)
        for r in rows.values():
            self.assertEqual((r["needs_human_review"], r["review_status"]), ("True", ""))
            self.assertEqual(len(r["sha256"]), 64)

        before = self.log.read_bytes()
        again = run("infer_damage.py", self.photos, "--log", self.log)
        self.expect(0, again)
        self.assertEqual(json.loads(again.stdout)["skipped"], 5)
        self.assertEqual(self.log.read_bytes(), before)
        self.expect(0, run("infer_damage.py", self.photos / "hole.png", "--log", self.log, "--force"))
        self.assertEqual(len(rows_of(self.log)), 6)

        before = self.log.read_bytes()
        self.expect(0, run("make_review_sheets.py", "--log", self.log))
        self.assertEqual(self.log.read_bytes(), before, "the log must not be changed")
        queue = rows_of(self.log.parent / "review_queue.csv")
        self.assertEqual(len(queue), 5, "a --force rerun must not list a photo twice")
        self.assertEqual(queue[-1]["triage_bucket"], "no_detection")
        self.assertEqual(queue[-1]["draft_severity_score"], "")
        sheet = base.read_image(self.log.parent / "sheets/sheet_001.jpg")
        self.assertEqual(sheet.shape[:2], (3 * (sheets.TILE + sheets.CAPTION), 3 * sheets.TILE))

    def test_exit_codes(self):
        hole = self.photos / "hole.png"
        self.expect(0, run("infer_damage.py", "--check"))
        self.expect(2, run("infer_damage.py", "--no-such-option"))
        self.expect(2, run("infer_damage.py", hole, "--log", self.dir / "log.txt"))
        self.expect(3, run("infer_damage.py", hole, "--model", self.dir / "none.onnx"))
        broken = self.dir / "broken.onnx"
        broken.write_bytes(base.MODEL_PATH.read_bytes()[:2_000_000])
        self.expect(4, run("infer_damage.py", hole, "--model", broken))
        self.expect(5, run("infer_damage.py", self.dir / "none.jpg"))
        empty = self.dir / "empty"
        empty.mkdir()
        self.expect(5, run("infer_damage.py", empty))
        (self.photos / "iphone.heic").write_bytes(b"not decodable")
        # A PNG whose header claims 100000 x 100000 pixels: OpenCV raises instead of returning None
        (self.photos / "a_huge.png").write_bytes(
            base64.b64decode("iVBORw0KGgoAAAANSUhEUgABhqAAAYagCAAAAACNOVQU") + b"\0" * 60)
        partly = run("infer_damage.py", self.photos, "--log", self.log)
        self.expect(5, partly)                                # the good photos are still logged
        self.assertEqual(len(rows_of(self.log)), 5)
        self.expect(2, run("make_review_sheets.py", "--log", self.dir / "none.csv"))


class Logic(TempFolder):
    @staticmethod
    def det(cls, conf, box=(0, 0, 50, 50)):
        return {"class": cls, "confidence": conf, "xyxy": list(box), "band": "review"}

    def test_severity(self):
        score = sheets.draft_severity
        self.assertEqual(score([self.det("hole", 1.0, (0, 0, 100, 100))], 100, 100), 100)
        self.assertGreater(score([self.det("hole", .4)], 100, 100), score([self.det("crack", .4)], 100, 100))
        self.assertGreater(score([self.det("crack", .4, (0, 0, 90, 90))], 100, 100),
                           score([self.det("crack", .4)], 100, 100))
        self.assertGreater(score([self.det("crack", .6)], 100, 100), score([self.det("crack", .4)], 100, 100))
        self.assertEqual(score([], 100, 100), "")

    def test_queue_order(self):
        def row(n, bucket, conf, status=""):
            return {"log_row": n, "triage_bucket": bucket, "conf": conf, "review_status": status,
                    "sha256": f"{n:064x}"}
        rows = [row(2, "review", .3), row(3, "no_detection", 0), row(4, "high_confidence", .6),
                row(5, "review", .4), row(6, "high_confidence", .9), row(7, "no_detection", 0),
                row(8, "high_confidence", .8, "confirmed")]
        queue, _ = sheets.build_queue(rows, no_detection=1)
        self.assertEqual([r["log_row"] for r in queue], [6, 4, 5, 2, 3])

    def test_old_log_is_upgraded(self):
        self.log.parent.mkdir()
        old = {"logged_at": "2026-12-26T21:00:00+03:00", "image_path": "C:/gone/ፎቶ.jpg", "model": "m",
               "engine": "opencv", "conf_threshold": "0.25", "high_conf": "0.5", "triage": "review",
               "detections": json.dumps([self.det("crack", .4)]), "review_status": "confirmed"}
        with open(self.log, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, base.V1_FIELDS)
            w.writeheader()
            w.writerow(old)
        base.ReviewLog(self.log).file.close()
        row = rows_of(self.log)[0]
        self.assertEqual({k: row[k] for k in old}, old)
        self.assertEqual((row["has_crack"], row["triage_bucket"], row["max_confidence"]),
                         ("True", "review", "0.4"))
        self.assertEqual(len(list(self.log.parent.glob("*.backup-*.csv"))), 1)

    def test_row_numbers_survive_blank_rows(self):
        self.log.parent.mkdir()
        good = ["t", "a.jpg", "m", "opencv", "0.1", "0.5", "review", json.dumps([self.det("hole", .4)]),
                "", "SHA", "640.0", "480.0", "1", "0.4", "False", "True", "review", "True"]
        with open(self.log, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(base.LOG_FIELDS)
            w.writerow([])                                    # an empty line ...
            w.writerow([""] * len(good))                      # ... and a cleared Excel row
            w.writerow(good)
        rows = sheets.load_rows(self.log)                     # 640.0: pandas rewrites 640 like this
        self.assertEqual([r["log_row"] for r in rows], [4])
        self.assertGreater(rows[0]["draft_severity_score"], 0)

    def test_verdict_codes(self):
        parse = audit.parse_status
        counts, tags, bad = parse("tp_hole*2; fp_crack, FAR wet sev_major")
        self.assertEqual((dict(counts), sorted(tags), bad),
                         ({"tp_hole": 2, "fp_crack": 1}, ["far", "sev_major", "wet"], []))
        self.assertEqual(parse("fp_box")[2], ["fp_box"])
        # one crack called a hole: a miss for crack and a false alarm for hole
        m = audit.class_metrics({"tp_crack": 3, "crack_called_hole": 1, "tp_hole": 1})
        self.assertEqual((m["crack"]["recall"], m["hole"]["precision"]), (0.75, 0.5))

    def test_other_csv_is_refused_untouched(self):
        self.log.parent.mkdir()
        self.log.write_text("a;b\n1;2\n")
        with self.assertRaises(base.LogFileError):
            base.ReviewLog(self.log)
        self.assertEqual(self.log.read_text(), "a;b\n1;2\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
