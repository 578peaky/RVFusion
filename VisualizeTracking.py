import cv2
import numpy as np

def visualize_tracking(video_path, point_cloud, output_path):
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    # Process each frame
    frame_id = 1
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Filter point cloud data for the current frame
        current_frame_points = [point for point in point_cloud if point[0] == frame_id]

        # Draw points on the frame
        for point in current_frame_points:
            carid, x, y, laneid, cartype = point[1], int(point[2]), int(point[3]), point[4], point[-3]
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(frame, f'Car {carid}', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(frame, f'Car {carid}', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(frame, f'Type {cartype}', (x, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        # Write the frame to the output video
        out.write(frame)
        frame_id += 1

        # Break the loop if we have processed all frames
        if frame_id > total_frames:
            break

    # Release everything if job is finished
    cap.release()
    out.release()
    cv2.destroyAllWindows()

# Example usage
video_path = 'data/data_20241031_170655/328cc6e0ff798d671f8dd41b1bf6fff7.mp4'
point_cloud = np.load('data/data_20241031_170655/cloest_img_point_withlaneid.npy', allow_pickle=True).tolist()
output_path = 'data/data_20241031_170655/tracking.avi'
visualize_tracking(video_path, point_cloud, output_path)