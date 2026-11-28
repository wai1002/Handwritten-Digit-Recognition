import paddleocr
import cv2

ocr = paddleocr.PaddleOCR()
# img = cv2.imread("test1.jpg")
txtresult = ocr.ocr("11.jpg", cls=True, det=True)[0]
# print(txtresult[0])
for i in range(len(txtresult)):
    txt = str(txtresult[i][1])
    print(txt.split("'")[1])


#  [[[[21.0, 30.0], [180.0, 30.0], [180.0, 109.0], [21.0, 109.0]], ('酷搜', 0.9979671239852905)]