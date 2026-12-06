# שמים את המערכת על מצלמה

```
pip install -r requirements-camera.txt
python camera_kit/run_camera.py --probe                              # איזה מצלמות מחוברות למחשב
python camera_kit/run_camera.py --source 0                           # מצלמת USB או מצלמת המחשב
python camera_kit/run_camera.py --source rtsp://user:pass@192.168.1.20/stream1
python camera_kit/run_camera.py --source video.mp4 --speed 0         # הקלטה, במהירות מקסימלית
python camera_kit/run_camera.py --source 0 --weights best.pt         # המודל המאומן שלך
```

מצלמה אחת = תהליך אחד. לשתי מצלמות מריצים פעמיים עם `--camera-id` שונה ו-`--port` שונה לחלון החי.

- **http://localhost:8090** החלון החי: כל תיבה שהגלאי מצא, ומה המערכת עושה איתה (שולחן, אנשים, חפצים, למה השולחן קיבל את המצב שלו, ומה המערכת קראה לו).
- **http://localhost:8000** לוח הבקרה (נפתח לבד אם לא רץ שרת).

## שני מצבים

| | בלי `--weights` (YOLO כללי) | עם המודל שלך |
|---|---|---|
| שולחן | "dining table" של COCO | מחלקות `table_empty/waiting_order/dining/dirty` |
| מצב השולחן | כלל: אנשים + חפצים על השולחן | המודל מחליט |
| צוות | לא קיים. `--staff-guess standing` מנחש לפי קופסה גבוהה וצרה | מחלקת `staff` |

מזהים לבד איזה מצב לפי שמות המחלקות במודל. סדר המחלקות באימון לא משנה.

## דגלים שכדאי להכיר
`--imgsz 1280` כשהשולחנות קטנים בפריים · `--fps 2` כמה פריימים בשנייה · `--conf 0.25` · `--device cuda:0` · `--no-send` רק לראות בלי לשלוח · `--tracker-min-conf` (כשהמערכת מתחילה על ידי הפקודה, ב-YOLO כללי הסף יורד לבד ל-`--conf`).
