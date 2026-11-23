import json
from pathlib import Path

json_path = Path("samples.json")
dataset_root = Path(".")

with json_path.open("r", encoding="utf-8") as f:
  data = json.load(f)

samples = data.get("samples", [])
print(f"Total samples: {len(samples)}")

records = []
missing_videos = 0

for s in samples:
  if not isinstance(s, dict):
    continue

  rel_path = s.get("filepath")
  gloss_obj = s.get("gloss")
  gloss = gloss_obj.get("label") if isinstance(gloss_obj, dict) else gloss_obj

  tags = s.get("tags")
  split = tags[0] if isinstance(tags, list) and len(tags) > 0 else None

  meta = s.get("metadata") if isinstance(s.get("metadata"), dict) else {}
  bbox_detections = (
      s.get("bounding_box", {}).get("detections", [])
      if isinstance(s.get("bounding_box"), dict)
      else []
  )
  bbox = (
      bbox_detections[0].get("bounding_box")
      if bbox_detections and isinstance(bbox_detections[0], dict)
      else None
  )

  resolved_path = None
  exists = False
  if rel_path:
    p = Path(rel_path)
    resolved_path = p if p.is_absolute() else (dataset_root / p)
    exists = resolved_path.exists()
    if not exists:
      missing_videos += 1

  records.append({
      "gloss": gloss,
      "split": split,
      "video_path": str(resolved_path) if resolved_path else None,
      "exists": exists,
      "frames": meta.get("total_frame_count"),
      "fps": meta.get("frame_rate"),
      "bbox": bbox,
  })

available_count = len(records) - missing_videos
print(
    f"Parsed {len(records)} records | Available locally: {available_count} |"
    f" Missing: {missing_videos}"
)

print("\nFirst 5 parsed records:")
for r in records[:5]:
  print(" ", r)