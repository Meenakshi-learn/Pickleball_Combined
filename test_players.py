import cv2
from existing.player_tracking import detect_players

cap = cv2.VideoCapture("compressed.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    players = detect_players(frame)

    print("Players:", players)

    cv2.imshow("frame", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
