import cv2
from ultralytics import YOLO
import numpy as np

# Dictionary for class names for vehicle classes
class_names = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

# --- Traffic Light Visualization & Timer Parameters ---
TRAFFIC_LIGHT_BOX_WIDTH = 50
TRAFFIC_LIGHT_BOX_HEIGHT = 120
LIGHT_RADIUS = 15
LIGHT_OFFSET = 20  # Spacing between lights

# --- Dynamic Green Light Parameters ---
MIN_GREEN_TIME = 8      # Minimum duration for a green light in seconds
MAX_GREEN_TIME = 25     # Maximum duration for a green light in seconds
BASE_GREEN_TIME = 5     # A base time to which extra time is added
VEHICLE_THRESHOLD = 5   # Number of vehicles after which time starts extending
TIME_PER_VEHICLE = 1.0  # Seconds to add for each vehicle above the threshold

def calculate_green_time(vehicle_count):
    """Calculates dynamic green light duration based on vehicle count."""
    if vehicle_count < VEHICLE_THRESHOLD:
        return MIN_GREEN_TIME
    else:
        extra_vehicles = vehicle_count - VEHICLE_THRESHOLD
        proposed_time = BASE_GREEN_TIME + (extra_vehicles * TIME_PER_VEHICLE)
        final_time = np.clip(proposed_time, MIN_GREEN_TIME, MAX_GREEN_TIME)
        return final_time

def draw_traffic_light(frame, top_left_x, top_left_y, light_state, remaining_time=None):
    """
    Draws a realistic traffic light on the frame.

    Args:
        frame (np.array): The image frame to draw on.
        top_left_x (int): X-coordinate of the top-left corner of the light box.
        top_left_y (int): Y-coordinate of the top-left corner of the light box.
        light_state (str): Current state ('red', 'yellow', 'green').
        remaining_time (int, optional): Time left if light is red. Defaults to None.
    """
    # Define colors
    RED_ACTIVE = (0, 0, 255)      # Bright Red
    RED_INACTIVE = (0, 0, 100)    # Dim Red
    YELLOW_ACTIVE = (0, 255, 255) # Bright Yellow
    YELLOW_INACTIVE = (0, 100, 100) # Dim Yellow
    GREEN_ACTIVE = (0, 255, 0)    # Bright Green
    GREEN_INACTIVE = (0, 100, 0)  # Dim Green
    BOX_COLOR = (50, 50, 50)      # Dark Grey for the light box

    # Draw the traffic light box
    bottom_right_x = top_left_x + TRAFFIC_LIGHT_BOX_WIDTH
    bottom_right_y = top_left_y + TRAFFIC_LIGHT_BOX_HEIGHT
    cv2.rectangle(frame, (top_left_x, top_left_y), (bottom_right_x, bottom_right_y), BOX_COLOR, -1)
    cv2.rectangle(frame, (top_left_x, top_left_y), (bottom_right_x, bottom_right_y), (200, 200, 200), 2)  # Border

    center_x = top_left_x + TRAFFIC_LIGHT_BOX_WIDTH // 2

    # Red Light
    red_center_y = top_left_y + LIGHT_OFFSET
    red_color = RED_ACTIVE if light_state == 'red' else RED_INACTIVE
    cv2.circle(frame, (center_x, red_center_y), LIGHT_RADIUS, red_color, -1)

    # Yellow Light (optional, but good for transition)
    yellow_center_y = top_left_y + TRAFFIC_LIGHT_BOX_HEIGHT // 2
    yellow_color = YELLOW_ACTIVE if light_state == 'yellow' else YELLOW_INACTIVE
    cv2.circle(frame, (center_x, yellow_center_y), LIGHT_RADIUS, yellow_color, -1)

    # Green Light
    green_center_y = bottom_right_y - LIGHT_OFFSET
    green_color = GREEN_ACTIVE if light_state == 'green' else GREEN_INACTIVE
    cv2.circle(frame, (center_x, green_center_y), LIGHT_RADIUS, green_color, -1)

    # Display remaining time if light is red
    if light_state == 'red' and remaining_time is not None:
        if remaining_time > 0:
            text_pos_x = top_left_x + TRAFFIC_LIGHT_BOX_WIDTH + 10  # To the right of the light
            text_pos_y = red_center_y + 10  # Align with red light
            cv2.putText(frame, f"{int(remaining_time)}s", (text_pos_x, text_pos_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

# Global variables for ROI points collection
roi_points = []
current_roi = []
rois = []
roi_labels = []
collecting_roi = False
current_roi_label = ""

def mouse_callback(event, x, y, flags, param):
    global roi_points, current_roi, rois, collecting_roi, current_roi_label, roi_labels
    if collecting_roi:
        if event == cv2.EVENT_LBUTTONDOWN:
            roi_points.append((x, y))
            cv2.circle(param, (x, y), 5, (0, 255, 255), -1)
            cv2.putText(param, f"{current_roi_label} Point {len(roi_points)}", (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            if len(roi_points) == 4:
                current_roi = np.array(roi_points, np.int32)
                rois.append(current_roi)
                roi_labels.append(current_roi_label)
                roi_points = []
                collecting_roi = False

def select_rois(frame):
    global collecting_roi, current_roi_label
    clone = frame.copy()
    cv2.namedWindow("Select ROIs")
    cv2.setMouseCallback("Select ROIs", mouse_callback, clone)

    instructions = "Click 4 points for each lane ROI. Press 'n' for next lane, 'q' to finish."
    print(instructions)
    lane_index = 1
    collecting_roi = True
    current_roi_label = f"lane_{lane_index}"

    while True:
        temp_frame = clone.copy()
        for i, roi in enumerate(rois):
            cv2.polylines(temp_frame, [roi], isClosed=True, color=(255, 0, 0), thickness=2)
            # Put lane label near the first point of ROI
            cv2.putText(temp_frame, roi_labels[i], tuple(roi[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        if collecting_roi and roi_points:
            for idx, point in enumerate(roi_points):
                cv2.circle(temp_frame, point, 5, (0, 255, 255), -1)
                cv2.putText(temp_frame, f"{current_roi_label} Point {idx+1}", (point[0] + 10, point[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.putText(temp_frame, instructions, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Select ROIs", temp_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('n') and not collecting_roi:
            lane_index += 1
            collecting_roi = True
            current_roi_label = f"Lane {lane_index}"
        elif key == ord('q'):
            break

    cv2.destroyWindow("Select ROIs")
    return rois, roi_labels

def main():
    # --- Initialization ---

    # Load the YOLOv8 model
    model = YOLO('yolov8s.pt')  # Use a suitable model size

    # Path to your video file
    video_path = "traffic.mp4"
    cap = cv2.VideoCapture(video_path)

    # Select ROIs interactively
    ret, frame = cap.read()
    if not ret:
        print("Failed to read video for ROI selection.")
        return

    rois, roi_labels = select_rois(frame)

    # List of vehicle classes YOLO can detect (adjust as needed)
    vehicle_classes = [2, 3, 5, 7]

    # --- Traffic Light Logic Variables ---
    # Assume two lanes: lane_1 and lane_2
    light_states = {'lane_1': 'green', 'lane_2': 'red'}
    current_green_duration = MIN_GREEN_TIME  # Initial green duration
    timer_start = cv2.getTickCount()

    # Initialize lane_timers_info for red light countdowns
    lane_timers_info = {
        'lane_1': {'red_start_time': None, 'active_green_duration': current_green_duration},  # Lane 1 starts green
        'lane_2': {'red_start_time': timer_start, 'active_green_duration': current_green_duration}  # Lane 2 starts red
    }

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # --- Object Detection ---
        results = model(frame)

        # Reset vehicle counts for each frame
        vehicle_counts = {label: 0 for label in roi_labels}

        # --- Counting and Visualization ---
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])

                if cls in vehicle_classes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # Draw bounding box for the vehicle
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Label the vehicle type
                    label = class_names.get(cls, "unknown")
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # Get center point of the bounding box
                    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2

                    # Check if the vehicle is in any ROI
                    for roi, roi_label in zip(rois, roi_labels):
                        if cv2.pointPolygonTest(roi, (center_x, center_y), False) >= 0:
                            vehicle_counts[roi_label] += 1
                            break

        # --- Traffic Light Decision Logic ---
        current_time_ticks = cv2.getTickCount()
        elapsed_time_seconds = (current_time_ticks - timer_start) / cv2.getTickFrequency()

        if elapsed_time_seconds >= current_green_duration:
            # Find the currently green lane
            green_lane_now = None
            for lane, state in light_states.items():
                if state == 'green':
                    green_lane_now = lane
                    break

            # Identify which lanes are currently red
            red_lanes = {lane: vehicle_counts.get(lane, 0) for lane, state in light_states.items() if state == 'red'}

            if not red_lanes:
                next_green_lane = green_lane_now
            else:
                # Find the red lane with the most vehicles
                next_green_lane = max(red_lanes, key=red_lanes.get)

            # Temporarily turn all lights red before setting the new green (visual safety gap)
            for lane in light_states:
                light_states[lane] = 'red'
                if lane == green_lane_now:
                    lane_timers_info[lane]['red_start_time'] = current_time_ticks

            # Set the winning lane to green
            light_states[next_green_lane] = 'green'

            # Calculate the green light duration for this winning lane
            vehicle_count_for_next_lane = vehicle_counts.get(next_green_lane, 0)
            current_green_duration = calculate_green_time(vehicle_count_for_next_lane)

            # Reset the master timer for the new green light
            timer_start = current_time_ticks

            # Update timer info for the lane that just turned green
            lane_timers_info[next_green_lane]['red_start_time'] = None
            lane_timers_info[next_green_lane]['active_green_duration'] = current_green_duration

            # For all other lanes (which are now red), update their red_start_time and the active green duration
            for lane, state in light_states.items():
                if state == 'red':
                    lane_timers_info[lane]['red_start_time'] = current_time_ticks
                    lane_timers_info[lane]['active_green_duration'] = current_green_duration

            print(f"Switching light. Next is {next_green_lane} for {current_green_duration:.2f} seconds.")


        # --- Display Info and ROIs ---
        for roi, roi_label in zip(rois, roi_labels):
            cv2.polylines(frame, [roi], isClosed=True, color=(255, 0, 0), thickness=2)
            # Display vehicle count near ROI
            count = vehicle_counts.get(roi_label, 0)
            cv2.putText(frame, f"{roi_label} Count: {count}", tuple(roi[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Draw realistic traffic lights with countdown timers
        # Lane 1 Traffic Light
        light1_pos_x, light1_pos_y = 100, 200  # Adjust positions as needed for your video
        remaining_time_lane1 = None
        if light_states['lane_1'] == 'red' and lane_timers_info['lane_1']['red_start_time'] is not None:
            time_since_red = (current_time_ticks - lane_timers_info['lane_1']['red_start_time']) / cv2.getTickFrequency()
            total_wait_time = lane_timers_info['lane_1']['active_green_duration']
            remaining_time_lane1 = total_wait_time - time_since_red
        draw_traffic_light(frame, light1_pos_x, light1_pos_y, light_states['lane_1'], remaining_time=remaining_time_lane1)

        # Lane 2 Traffic Light
        light2_pos_x, light2_pos_y = 600, 200  # Adjust positions as needed
        remaining_time_lane2 = None
        if light_states['lane_2'] == 'red' and lane_timers_info['lane_2']['red_start_time'] is not None:
            time_since_red = (current_time_ticks - lane_timers_info['lane_2']['red_start_time']) / cv2.getTickFrequency()
            total_wait_time = lane_timers_info['lane_2']['active_green_duration']
            remaining_time_lane2 = total_wait_time - time_since_red
        draw_traffic_light(frame, light2_pos_x, light2_pos_y, light_states['lane_2'], remaining_time=remaining_time_lane2)

        # --- Show Frame and Handle Exit ---
        cv2.imshow("AI Smart Traffic System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
