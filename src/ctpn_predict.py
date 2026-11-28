# -*- coding:utf-8 -*-
# '''
# Created on 18-12-11 上午10:03
#
# @Author: Greg Gao(laygin)
# '''
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import cv2
import numpy as np
import paddleocr
import torch
import torch.nn.functional as F
from ctpn_model import CTPN_Model
from ctpn_utils import gen_anchor, bbox_transfor_inv, clip_box, filter_bbox, nms, TextProposalConnectorOriented
from ctpn_utils import resize
import config

prob_thresh = 0.20
width = 960
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
weights = os.path.join(config.checkpoints_dir, 'CTPN.pth')  # 'ctpn_ep17_0.0544_0.1125_0.1669.pth')
ocr = paddleocr.PaddleOCR(use_angle_cls=True, show_log=False)
model = CTPN_Model()
model.load_state_dict(torch.load(weights, map_location=device)['model_state_dict'])
model.to(device)
model.eval()


def dis(image):
    cv2.imshow('image', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def get_det_boxes(image, display=True):
    image = resize(image, height=720)
    txtresult = ocr.ocr(image, cls=True, det=True)[0]
    image_c = image.copy()
    h, w = image.shape[:2]
    image = image.astype(np.float32) - config.IMAGE_MEAN
    image = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).float()

    # img = cv2.imread("test1.jpg")

    with torch.no_grad():
        image = image.to(device)
        cls, regr = model(image)
        cls_prob = F.softmax(cls, dim=-1).cpu().numpy()
        regr = regr.cpu().numpy()
        anchor = gen_anchor((int(h / 16), int(w / 16)), 16)
        bbox = bbox_transfor_inv(anchor, regr)
        bbox = clip_box(bbox, [h, w])
        # print(bbox.shape)

        fg = np.where(cls_prob[0, :, 1] > prob_thresh)[0]
        # print(np.max(cls_prob[0, :, 1]))
        select_anchor = bbox[fg, :]
        select_score = cls_prob[0, fg, 1]
        select_anchor = select_anchor.astype(np.int32)
        # print(select_anchor.shape)
        keep_index = filter_bbox(select_anchor, 16)

        # nms
        select_anchor = select_anchor[keep_index]
        select_score = select_score[keep_index]
        select_score = np.reshape(select_score, (select_score.shape[0], 1))
        nmsbox = np.hstack((select_anchor, select_score))
        keep = nms(nmsbox, 0.3)
        # print(keep)
        select_anchor = select_anchor[keep]
        select_score = select_score[keep]

        # text line-
        textConn = TextProposalConnectorOriented()
        text = textConn.get_text_lines(select_anchor, select_score, [h, w])
        for i in range(len(txtresult)):
            txt = str(txtresult[i][1])
            xyxy = txtresult[i][0]
            # print(xyxy)
            x1, y1 = xyxy[3], xyxy[1]
            output_txt = txt.split("'")[1]
            # print(output_txt)
            # print(x1, y1)
            if display:
                cv2.rectangle(image_c, (int(x1[0]), int(x1[1])), (int(y1[0]), int(y1[1])), (0, 0, 255), 2)
                cv2.putText(image_c, output_txt, (int(x1[0]) * 2, int(y1[1] + 200)), cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (255, 0, 0),
                            2,
                            cv2.LINE_AA)
                for i in text:
                    s = str(round(i[-1] * 100, 2)) + '%'
                    print(s)

        return text, image_c


if __name__ == '__main__':
    img_path = '11.jpg'
    image = cv2.imread(img_path)
    text, image = get_det_boxes(image)
    # cv2.imwrite('t.jpg', image)
    dis(image)
