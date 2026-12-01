"""Quick helper: find which camera indexes work on this computer."""

import os

import cv2


def main(max_index: int = 4) -> None:
    for i in range(max_index):
        # CAP_DSHOW is more reliable for webcams on Windows
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"Camera index {i} is available.")
            ret, frame = cap.read()
            if ret:
                try:
                    cv2.imshow(f"Camera {i}", frame)
                    cv2.waitKey(1000)  # show each camera for 1 second
                    cv2.destroyAllWindows()
                except cv2.error:
                    print("  (No display available, skipping preview.)")
        else:
            print(f"Camera index {i} is not available.")
        cap.release()


if __name__ == "__main__":
    main()
