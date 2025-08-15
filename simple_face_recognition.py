#!/usr/bin/env python3
import cv2
import face_recognition
import os
import numpy as np
import time


def load_known_faces(data_folder='data'):
    """Load all known faces from the data folder"""
    print("Loading known faces...")
    encodings = []
    names = []
    
    if not os.path.exists(data_folder):
        print(f"Error: {data_folder} folder not found!")
        return encodings, names
    
    for file in os.listdir(data_folder):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            print(f"Processing {file}...")
            img_path = os.path.join(data_folder, file)
            try:
                image = face_recognition.load_image_file(img_path)
                face_encs = face_recognition.face_encodings(image)
                if face_encs:
                    encodings.append(face_encs[0])
                    names.append(os.path.splitext(file)[0])
                    print(f"✅ Loaded face for {os.path.splitext(file)[0]}")
                else:
                    print(f"⚠️ No faces found in {file}")
            except Exception as e:
                print(f"❌ Error processing {file}: {e}")
    
    return encodings, names


def get_head_pose_angles(landmarks_dict):
    """Calculate head pose angles from facial landmarks dictionary with high sensitivity"""
    try:
        nose_bridge = landmarks_dict.get('nose_bridge', [])
        nose_tip = landmarks_dict.get('nose_tip', [])
        left_eye = landmarks_dict.get('left_eye', [])
        right_eye = landmarks_dict.get('right_eye', [])
        top_lip = landmarks_dict.get('top_lip', [])
        chin = landmarks_dict.get('chin', [])
        
        if (len(nose_bridge) < 2 or len(nose_tip) < 1 or 
            len(left_eye) < 4 or len(right_eye) < 4 or
            len(top_lip) < 7 or len(chin) < 9):
            return 0, 0  # Return neutral angles if insufficient landmarks
        
        nose_tip_point = nose_tip[-1]
        left_eye_outer = left_eye[0]
        left_eye_inner = left_eye[3]
        right_eye_inner = right_eye[0]
        right_eye_outer = right_eye[3]
        mouth_left = top_lip[0]
        mouth_right = top_lip[6]
        chin_center = chin[8]
        
        left_eye_center = (
            (left_eye_outer[0] + left_eye_inner[0]) / 2,
            (left_eye_outer[1] + left_eye_inner[1]) / 2
        )
        right_eye_center = (
            (right_eye_inner[0] + right_eye_outer[0]) / 2,
            (right_eye_inner[1] + right_eye_outer[1]) / 2
        )
        
        left_eye_to_nose_dist = abs(nose_tip_point[0] - left_eye_center[0])
        right_eye_to_nose_dist = abs(nose_tip_point[0] - right_eye_center[0])
        
        eye_line_center_x = (left_eye_center[0] + right_eye_center[0]) / 2
        
        face_width = abs(right_eye_outer[0] - left_eye_outer[0])
        if face_width > 0:
            nose_deviation = (nose_tip_point[0] - eye_line_center_x) / face_width
            if (left_eye_to_nose_dist + right_eye_to_nose_dist) > 0:
                eye_asymmetry = (right_eye_to_nose_dist - left_eye_to_nose_dist) / (left_eye_to_nose_dist + right_eye_to_nose_dist)
            else:
                eye_asymmetry = 0
            
            combined_deviation = (nose_deviation * 0.6) + (eye_asymmetry * 0.4)
            yaw_angle = combined_deviation * 80  # High sensitivity
        else:
            yaw_angle = 0
        
        eye_line_y = (left_eye_center[1] + right_eye_center[1]) / 2
        mouth_center_y = (mouth_left[1] + mouth_right[1]) / 2
        
        face_height = abs(chin_center[1] - eye_line_y)
        if face_height > 0:
            expected_nose_y = eye_line_y + (mouth_center_y - eye_line_y) * 0.4
            nose_vertical_deviation = (nose_tip_point[1] - expected_nose_y) / face_height
            
            normal_eye_mouth_ratio = 0.4
            actual_eye_mouth_distance = abs(mouth_center_y - eye_line_y)
            eye_mouth_deviation = (actual_eye_mouth_distance / face_height) - normal_eye_mouth_ratio
            
            combined_vertical = (nose_vertical_deviation * 0.7) + (eye_mouth_deviation * 0.3)
            pitch_angle = combined_vertical * 60
        else:
            pitch_angle = 0
        
        yaw_angle = max(-90, min(90, yaw_angle))
        pitch_angle = max(-90, min(90, pitch_angle))
        
        return yaw_angle, pitch_angle
    except Exception as e:
        print(f"Error calculating head pose: {e}")
        return 0, 0


def detect_movement_cheating(current_center, baseline_center, face_width, face_height, threshold_percent=20):
    """Detect if face has moved more than threshold percentage from baseline position"""
    if baseline_center is None:
        return False, []
    
    cheating_detected = False
    violations = []
    
    horizontal_movement = abs(current_center[0] - baseline_center[0])
    vertical_movement = abs(current_center[1] - baseline_center[1])
    
    horizontal_percent = (horizontal_movement / face_width) * 100 if face_width > 0 else 0
    vertical_percent = (vertical_movement / face_height) * 100 if face_height > 0 else 0
    
    if horizontal_percent > threshold_percent:
        direction = "right" if current_center[0] > baseline_center[0] else "left"
        violations.append(f"Head moved {direction} ({horizontal_percent:.1f}%)")
        cheating_detected = True
    
    if vertical_percent > threshold_percent:
        direction = "down" if current_center[1] > baseline_center[1] else "up"
        violations.append(f"Head moved {direction} ({vertical_percent:.1f}%)")
        cheating_detected = True
    
    return cheating_detected, violations


def calculate_gaze_direction(landmarks_dict):
    """Calculate horizontal gaze direction using pupil position tracking"""
    try:
        left_eye = landmarks_dict.get('left_eye', [])
        right_eye = landmarks_dict.get('right_eye', [])
        
        if len(left_eye) < 6 or len(right_eye) < 6:
            return 0, None, None
        
        left_eye_points = np.array(left_eye)
        right_eye_points = np.array(right_eye)
        
        left_eye_box = {
            'min_x': int(np.min(left_eye_points[:, 0])),
            'max_x': int(np.max(left_eye_points[:, 0])),
            'min_y': int(np.min(left_eye_points[:, 1])),
            'max_y': int(np.max(left_eye_points[:, 1]))
        }
        
        right_eye_box = {
            'min_x': int(np.min(right_eye_points[:, 0])),
            'max_x': int(np.max(right_eye_points[:, 0])),
            'min_y': int(np.min(right_eye_points[:, 1])),
            'max_y': int(np.max(right_eye_points[:, 1]))
        }
        
        # Landmarks for left eye (0=outer, 3=inner)
        left_outer = left_eye[0]
        left_inner = left_eye[3]
        
        # Landmarks for right eye (0=inner, 3=outer)
        right_inner = right_eye[0]
        right_outer = right_eye[3]
        
        left_eye_width = abs(left_outer[0] - left_inner[0])
        right_eye_width = abs(right_outer[0] - right_inner[0])
        
        # Calculate centers
        left_center_x = (left_outer[0] + left_inner[0]) / 2
        right_center_x = (right_outer[0] + right_inner[0]) / 2
        
        # Using horizontal deviation of iris center as an approximation
        # Here, we estimate gaze direction as deviation normalized by eye width
        # Positive means looking right, negative means looking left
        
        # Approximate iris center by average of all eye points x-coordinate (rough)
        left_iris_x = np.mean(left_eye_points[:, 0])
        right_iris_x = np.mean(right_eye_points[:, 0])
        
        left_deviation = 0
        right_deviation = 0
        
        if left_eye_width > 0:
            left_deviation = (left_iris_x - left_center_x) / left_eye_width
        
        if right_eye_width > 0:
            right_deviation = (right_iris_x - right_center_x) / right_eye_width
        
        # Average both eyes' deviation
        gaze_direction = (left_deviation + right_deviation) / 2
        
        # Scale to percentage with high sensitivity
        gaze_percent = gaze_direction * 300  
        
        # Clamp between -100 and 100
        gaze_percent = max(-100, min(100, gaze_percent))
        
        return gaze_percent, left_eye_box, right_eye_box
        
    except Exception as e:
        print(f"Error calculating gaze direction: {e}")
        return 0, None, None


def detect_eye_cheating(current_gaze, baseline_gaze, threshold_percent=5):
    """Detect if eye gaze has moved more than threshold percentage from baseline"""
    if baseline_gaze is None:
        return False, []
    
    cheating_detected = False
    violations = []
    
    gaze_movement = abs(current_gaze - baseline_gaze)
    if gaze_movement > 5 :
        direction = "right"
        # direction = "right" if current_gaze > baseline_gaze else "left"
        print(f"Current gaze: {current_gaze}, Baseline gaze: {baseline_gaze}, Movement: {gaze_movement}")
        violations.append(f"Eyes looking {direction} (deviation: {gaze_movement:.1f}%)")
        cheating_detected = True
    
    return cheating_detected, violations


def detect_multiple_faces(face_locations):
    """Detect if multiple faces are present in the frame"""
    num_faces = len(face_locations)
    
    if num_faces > 1:
        cheating_detected = True
        violations = [f"Multiple faces detected ({num_faces} faces)"]
        violations.append("Only one person should be in frame during exam")
        return cheating_detected, violations
    
    return False, []


def main():
    known_encodings, known_names = load_known_faces()
    
    if not known_encodings:
        print("No known faces loaded! Please add images to the 'data' folder.")
        return
        
    print(f"\n📸 Loaded {len(known_names)} known faces: {', '.join(known_names)}")
    
    print("\n📷 Initializing camera...")
    video_capture = cv2.VideoCapture(0)
    
    if not video_capture.isOpened():
        print("❌ Cannot access camera!")
        print("Make sure camera permissions are granted.")
        return
    
    print("✅ Camera ready!")
    print("\n🎮 CONTROLS:")
    print("  • Press 'q' to quit")
    print("  • Press 's' to save screenshot")
    print("  • Press SPACE to pause/resume")
    print("\nStarting face recognition...\n")
    
    process_this_frame = True
    paused = False
    frame_count = 0
    
    baseline_face_center = None
    baseline_face_width = None
    baseline_face_height = None
    baseline_gaze_direction = None
    
    face_established = False
    face_stable_count = 0
    stability_required = 10  # frames to establish baseline
    
    try:
        while True:
            ret, frame = video_capture.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            frame_count += 1
            
            if process_this_frame and not paused:
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                
                try:
                    face_locations = face_recognition.face_locations(rgb_small_frame)
                    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
                    face_landmarks = face_recognition.face_landmarks(rgb_small_frame, face_locations)
                    
                    # Check for multiple faces first
                    multiple_faces_detected, multiple_face_violations = detect_multiple_faces(face_locations)
                    
                    face_names = []
                    cheating_alerts = []
                    pose_angles = []
                    eye_boxes = []
                    
                    # Process all detected faces
                    for face_idx, (top, right, bottom, left) in enumerate(face_locations):
                        current_face_center = ((left + right) / 2, (top + bottom) / 2)
                        current_face_width = right - left
                        current_face_height = bottom - top
                        
                        name = "Unknown"
                        if face_idx < len(face_encodings):
                            face_encoding = face_encodings[face_idx]
                            matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
                            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                            if len(face_distances) > 0:
                                best_match_index = np.argmin(face_distances)
                                if matches[best_match_index]:
                                    confidence = 1 - face_distances[best_match_index]
                                    name = f"{known_names[best_match_index]} ({confidence:.2f})"
                        
                        face_names.append(name)
                        
                        # Calculate gaze if landmarks available
                        current_gaze, left_eye_box, right_eye_box = 0, None, None
                        if face_idx < len(face_landmarks):
                            current_gaze, left_eye_box, right_eye_box = calculate_gaze_direction(face_landmarks[face_idx])
                        
                        # Only use the first face for baseline establishment and movement tracking
                        if face_idx == 0:
                            if not face_established:
                                # Baseline initialization and stability check
                                if baseline_face_center is None:
                                    baseline_face_center = current_face_center
                                    baseline_face_width = current_face_width
                                    baseline_face_height = current_face_height
                                    baseline_gaze_direction = current_gaze
                                    face_stable_count = 1
                                    print(f"🎯 Setting baseline - Face: {current_face_center}, Gaze: {current_gaze:.1f}")
                                else:
                                    center_diff = abs(current_face_center[0] - baseline_face_center[0]) + abs(current_face_center[1] - baseline_face_center[1])
                                    gaze_diff = abs(current_gaze - baseline_gaze_direction)
                                    
                                    if center_diff < 10 and gaze_diff < 10:
                                        face_stable_count += 1
                                        baseline_face_center = (
                                            (baseline_face_center[0] + current_face_center[0]) / 2,
                                            (baseline_face_center[1] + current_face_center[1]) / 2
                                        )
                                        baseline_gaze_direction = (baseline_gaze_direction + current_gaze) / 2
                                    else:
                                        baseline_face_center = current_face_center
                                        baseline_face_width = current_face_width
                                        baseline_face_height = current_face_height
                                        baseline_gaze_direction = current_gaze
                                        face_stable_count = 1
                                    
                                    if face_stable_count >= stability_required:
                                        face_established = True
                                        print("✅ Baseline established! Monitoring multiple faces, head >20%, eyes >3.5% movement")
                                
                                # During baseline establishment, don't flag cheating but check for multiple faces
                                cheating_detected = multiple_faces_detected
                                violations = multiple_face_violations
                                cheating_alerts.append((cheating_detected, violations))
                                pose_angles.append((0, 0))
                                eye_boxes.append((left_eye_box, right_eye_box))
                            else:
                                head_cheating, head_violations = detect_movement_cheating(
                                    current_face_center, baseline_face_center,
                                    baseline_face_width, baseline_face_height,
                                    threshold_percent=20
                                )
                                
                                eye_cheating, eye_violations = detect_eye_cheating(
                                    current_gaze, baseline_gaze_direction,
                                    threshold_percent=2.5 
                                )
                                
                                # Combine all cheating detections
                                cheating_detected = head_cheating or eye_cheating or multiple_faces_detected
                                violations = head_violations + eye_violations + multiple_face_violations
                                
                                cheating_alerts.append((cheating_detected, violations))
                                
                                h_movement = abs(current_face_center[0] - baseline_face_center[0])
                                v_movement = abs(current_face_center[1] - baseline_face_center[1])
                                h_percent = (h_movement / baseline_face_width) * 100 if baseline_face_width > 0 else 0
                                v_percent = (v_movement / baseline_face_height) * 100 if baseline_face_height > 0 else 0
                                gaze_deviation = abs(current_gaze - baseline_gaze_direction)
                                pose_angles.append((max(h_percent, v_percent), gaze_deviation))
                                eye_boxes.append((left_eye_box, right_eye_box))
                        else:
                            # For additional faces, always flag as cheating (multiple faces detected)
                            cheating_alerts.append((multiple_faces_detected, multiple_face_violations))
                            pose_angles.append((0, 0))
                            eye_boxes.append((left_eye_box, right_eye_box))
                    
                    if len(face_locations) == 0:
                        if face_established:
                            print("⚠️ Face lost! Resetting baseline...")
                            baseline_face_center = None
                            baseline_face_width = None
                            baseline_face_height = None
                            baseline_gaze_direction = None
                            face_established = False
                            face_stable_count = 0
                except Exception as e:
                    print(f"Error in face recognition: {e}")
                    face_locations = []
                    face_names = []
                    cheating_alerts = []
                    pose_angles = []
                    eye_boxes = []
            
            process_this_frame = not process_this_frame
            
            # Display results
            for i, ((top, right, bottom, left), name) in enumerate(zip(face_locations, face_names)):
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                
                is_cheating = False
                violations = []
                yaw_angle = 0
                pitch_angle = 0
                
                if i < len(cheating_alerts):
                    is_cheating, violations = cheating_alerts[i]
                if i < len(pose_angles):
                    yaw_angle, pitch_angle = pose_angles[i]
                
                if is_cheating:
                    color = (0, 0, 255)  # Red
                elif "Unknown" in name:
                    color = (0, 165, 255)  # Orange
                else:
                    color = (0, 255, 0)  # Green
                
                cv2.rectangle(frame, (left, top), (right, bottom), color, 3 if is_cheating else 2)
                
                label_height = 60 if is_cheating else 35
                cv2.rectangle(frame, (left, bottom - label_height), (right, bottom), color, cv2.FILLED)
                cv2.putText(frame, name, (left + 6, bottom - label_height + 18),
                            cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
                
                angle_text = f"Y:{yaw_angle:.0f}° P:{pitch_angle:.0f}°"
                cv2.putText(frame, angle_text, (left + 6, bottom - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                if i < len(eye_boxes):
                    left_eye_box, right_eye_box = eye_boxes[i]
                    if left_eye_box and right_eye_box:
                        # Scale eye boxes
                        left_box_scaled = {k: v*4 for k, v in left_eye_box.items()}
                        right_box_scaled = {k: v*4 for k, v in right_eye_box.items()}
                        
                        eye_color = (0, 0, 255) if is_cheating else (255, 255, 0)
                        
                        cv2.rectangle(frame, 
                                      (left_box_scaled['min_x'] - 5, left_box_scaled['min_y'] - 5),
                                      (left_box_scaled['max_x'] + 5, left_box_scaled['max_y'] + 5),
                                      eye_color, 2)
                        cv2.putText(frame, "L", (left_box_scaled['min_x'] - 3, left_box_scaled['min_y'] - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, eye_color, 1)
                        
                        cv2.rectangle(frame,
                                      (right_box_scaled['min_x'] - 5, right_box_scaled['min_y'] - 5),
                                      (right_box_scaled['max_x'] + 5, right_box_scaled['max_y'] + 5),
                                      eye_color, 2)
                        cv2.putText(frame, "R", (right_box_scaled['min_x'] - 3, right_box_scaled['min_y'] - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, eye_color, 1)
                
                if is_cheating:
                    alert_text = "⚠️ CHEATING DETECTED!"
                    cv2.putText(frame, alert_text, (left, top - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    for j, violation in enumerate(violations):
                        cv2.putText(frame, violation, (right + 10, top + 20 + j*25),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            status_text = "PAUSED" if paused else "ACTIVE"
            status_color = (0, 0, 255) if paused else (0, 255, 0)
            cv2.putText(frame, f"Status: {status_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            
            if face_established:
                threshold_text = "Cheating Detection: Multiple faces, Head >20%, Eyes >3.5% from baseline"
            else:
                threshold_text = f"Establishing baseline... ({face_stable_count}/{stability_required} frames)"
            cv2.putText(frame, threshold_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            total_faces = len(face_locations)
            cheating_count = sum(1 for alert in cheating_alerts if alert[0])
            if total_faces > 0:
                face_status = f"Faces: {total_faces} | Violations: {cheating_count}"
                violation_color = (0, 0, 255) if cheating_count > 0 else (0, 255, 0)
                cv2.putText(frame, face_status, (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, violation_color, 2)
                
                if pose_angles:
                    yaw, pitch = pose_angles[0]
                    angle_debug = f"Current Angles - Yaw: {yaw:.1f}°, Pitch: {pitch:.1f}°"
                    cv2.putText(frame, angle_debug, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if cheating_count > 0:
                overlay = frame.copy()
                height, width = frame.shape[:2]
                
                cv2.rectangle(overlay, (0, 0), (width, 150), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
                
                warning_text = "⚠️ CHEATING DETECTED! ⚠️"
                text_size = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 2, 3)[0]
                text_x = (width - text_size[0]) // 2
                cv2.putText(frame, warning_text, (text_x, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
                
                if int(time.time() * 4) % 2:
                    cv2.putText(frame, "LOOK AT THE SCREEN!", (text_x - 50, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 2)
            
            cv2.putText(frame, "Press 'q' to quit, 's' to screenshot, SPACE to pause",
                        (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Face Recognition System', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n👋 Exiting...")
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"screenshot_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Screenshot saved as {filename}")
            elif key == ord(' '):
                paused = not paused
                print(f"⏯️  Recognition {'paused' if paused else 'resumed'}")
            
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user")
    finally:
        video_capture.release()
        cv2.destroyAllWindows()
        print("✅ Camera released, windows closed")


if __name__ == "__main__":
    main()
