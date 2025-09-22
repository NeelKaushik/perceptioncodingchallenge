import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

bboxes = pd.read_csv("dataset/bbox_light.csv")
bboxes['center_x'] = (bboxes['x1'] + bboxes['x2']) / 2
bboxes['center_y'] = (bboxes['y1'] + bboxes['y2']) / 2

def get_3d_position(frame_id, u, v):
    frame_id = int(frame_id) + 165
    xyz = np.load(f"dataset/xyz/depth{frame_id:06d}.npz")["xyz"]
    X, Y, Z, I = xyz[v, u]
    return X, Y, Z, I

frame_1 = bboxes[bboxes['frame'] == 1]
u, v = frame_1['center_x'].values[0], frame_1['center_y'].values[0]
X, Y, Z, I = get_3d_position(0, int(u), int(v))

trajectory_x = []
trajectory_y = []

for i, row in bboxes.iterrows():
    u, v = row['center_x'], row['center_y']
    if (row['frame'] == 1.0 or row['frame'] == 3.0 or row['frame'] == 6.0 or row['frame'] > 133.0):
        continue
    X, Y, Z, I = get_3d_position(row['frame'], int(u), int(v))
    trajectory_x.append(X)
    trajectory_y.append(Y)

fig, ax = plt.subplots()
ax.scatter(trajectory_x, trajectory_y, color="blue")
ax.set_xlabel("X (meters)")
ax.set_ylabel("Y (meters)")
plt.title("Ego-Vehicle Trajectory in BEV")
plt.savefig("trajectory.png")
plt.show()

fig, ax = plt.subplots()

def update(frame):
    ax.clear()
    ax.scatter(trajectory_x[:frame], trajectory_y[:frame], color="blue")
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_title(f"Ego-Vehicle Trajectory - Frame {frame}")
