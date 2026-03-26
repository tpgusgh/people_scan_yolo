import cv2
from ultralytics import YOLO

# YOLOv8 모델 로드 (최초 실행 시 자동 다운로드) 시간 좀 걸림
model = YOLO("yolov8n.pt")  
# 웹캠 열기 (0: 기본 웹캠)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("웹캠 실행 중... 종료하려면 'q'를 누르세요.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("웹캠에서 프레임을 읽을 수 없습니다.")
        break

    # YOLOv8 추론 (classes=0: 사람만 감지)
    results = model(frame, classes=0, conf=0.5, verbose=False)

    person_count = 0

    for result in results:
        boxes = result.boxes
        for box in boxes:
            # 바운딩 박스 좌표
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            person_count += 1

            # 바운딩 박스 그리기
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 신뢰도 표시
            label = f"Person {conf:.2f}"
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                frame,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                (0, 255, 0),
                -1,
            )
            cv2.putText(
                frame, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )

    # 감지된 사람 수 표시
    count_text = f"People: {person_count}"
    cv2.rectangle(frame, (10, 10), (200, 50), (0, 0, 0), -1)
    cv2.putText(
        frame, count_text, (15, 38),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
    )

    cv2.imshow("YOLOv8 Person Detection", frame)

    # 'q' 키로 종료
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("종료되었습니다.")