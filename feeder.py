# 입력 영상 로드 및 처리: opencv
# 스켈레톤 정보 추출: DEKR, MotionBERT
# 모델에 입력할 수 있는 형태로 리턴: 실증을 위한 인퍼런스 시에는 굳이 저장할 필요 없음

'''
mp4 -> feeder.py -> Inputs(...)
'''
from typing import Dict
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import torch

import tools.hrnet.run
import tools.motionbert.inference as motionbert

class ResizedPad(object):
    def __init__(self, output_size):
        assert isinstance(output_size, (int, tuple))
        self.output_size = output_size
        self.pad_color = (0, 0, 0)
    
    def __call__(self, vid):
        c, t, h, w = vid.shape
        scale = self.output_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        
        pad_w, pad_h = self.output_size - new_w, self.output_size - new_h
        top, bot, left, right = pad_h // 2, pad_h - (pad_h // 2), pad_w // 2, pad_w - (pad_w // 2)
        
        result = []
        for ind in range(t):
            frame = vid[:, ind, :, :].permute(1, 2, 0).numpy()
            resized_frame = cv2.resize(frame, (new_w, new_h))
            padded_frame = cv2.copyMakeBorder(resized_frame, top, bot, left, right,
                                            borderType=cv2.BORDER_CONSTANT, value=self.pad_color)
            
            result.append(torch.from_numpy(padded_frame).permute(2, 0, 1))
        
        return torch.stack(result, dim=1)

def pose_feeder(filepath: str, target_size, target_fps):
    # Loading a video
    input_vid = cv2.VideoCapture(filepath)
    fps = input_vid.get(cv2.CAP_PROP_FPS)
    if fps < target_fps:
        raise ValueError('desired target fps is ' + str(target_fps) + ' but video fps is ' + str(fps))
    duration = int(input_vid.get(cv2.CAP_PROP_FRAME_COUNT)) // fps # sec
    
    vid_size = (input_vid.get(cv2.CAP_PROP_FRAME_WIDTH), input_vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    pose2d = np.stack(tools.hrnet.run.main(input_vid, duration, vid_size, fps, target_size=512, target_fps=10))
    pose3d = motionbert.main(pose2d, vid_size)
    
    return pose2d, pose3d

def visualization(pose3d, save):
    bones = [[0, 1], [1, 2], [2, 3], [0, 4], [4, 5], [5, 6], [0, 7], [7, 8], [8, 9], [9, 10], [8, 11], [11, 12], [12, 13], [8, 14], [14, 15], [15, 16]] # MotionBERT; Human3.6M

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=12., azim=80)

    def update(frame):
        ax.clear()
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([-1, 1])
        frame_data = pose3d[frame]
        
        for bone in bones:
            joint1, joint2 = bone
            ax.plot([-frame_data[joint1, 0], -frame_data[joint2, 0]],
                    [-frame_data[joint1, 2], -frame_data[joint2, 2]],
                    [-frame_data[joint1, 1], -frame_data[joint2, 1]], 'ro-', markersize=3)

    # 애니메이션 생성
    ani = FuncAnimation(fig, update, frames=pose3d.shape[0])
    ani.save(f'{save}.mp4',fps=10)
    plt.cla()

def _norm(v):
    n = np.linalg.norm(v)
    
    return v / n if n != 0 else v

def get_shoulder_degree_from_local_sagital_plane(pose):
    thorax = pose[8]
    hip = pose[0]
    l_shoulder = pose[11]
    r_shoulder = pose[14]
    r_elbow = pose[15]
    shoulder = np.subtract(r_shoulder, l_shoulder)
    
    z_axis = _norm(thorax - hip)
    x_axis = _norm(shoulder)
    y_axis = _norm(np.cross(z_axis, x_axis))
    
    n_hat = x_axis
    
    r_upper_arm = np.subtract(r_shoulder, r_elbow)
    torso = np.subtract(thorax, hip)
    
    arm_proj = r_upper_arm - np.dot(r_upper_arm, n_hat) * n_hat
    torso_proj = torso - np.dot(torso, n_hat) * n_hat
    
    cos_t = np.clip(np.dot(_norm(torso_proj), _norm(arm_proj)), -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_t))
    
    sign_val = np.dot(np.cross(torso_proj, arm_proj), n_hat)
    
    angle_signed = angle if sign_val >= 0 else -angle
    
    return angle_signed

if __name__=="__main__":
    filepath = 'clip_move.mp4'
    filename = filepath.split('.')[0]
    pose2d, pose3d = pose_feeder(filepath, target_size=512, target_fps=10)
    np.save(f'pose2d_{filename}.npy', pose2d)
    np.save(f'pose3d_{filename}.npy', pose3d)
    # pose3d = np.load(f'pose3d_{filename}.npy')
    # print(pose3d.shape)
    visualization(pose3d, f'pose_{filename}.mp4')

    theta_list = [get_shoulder_degree_from_local_sagital_plane(pose) for pose in pose3d]

    fig = plt.figure()
    plt.plot(theta_list)
    plt.savefig(f'degrees_{filename}.png')