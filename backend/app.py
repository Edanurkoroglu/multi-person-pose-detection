import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from ultralytics import YOLO
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO
import base64

app = Flask(__name__)
CORS(app)

app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['ANALYSIS_FOLDER'] = 'analysis_results'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True, mode=0o777)
os.makedirs(app.config['ANALYSIS_FOLDER'], exist_ok=True, mode=0o777)

import time
from datetime import datetime

@app.route('/')
def index():
    return render_template('index-revize.html')

@app.route('/start_camera', methods=['GET'])
def start_camera():
    """Endpoint to check if camera is available"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return jsonify({"status": "error", "message": "Camera not available"})
    cap.release()
    return jsonify({"status": "success", "message": "Camera available"})

@app.route('/capture_video', methods=['POST'])
def capture_video():
    """Endpoint to capture video from camera"""
    try:
        duration = int(request.form.get('duration', 5))  # Default 5 seconds
        if duration <= 0 or duration > 30:  # Limit to 30 seconds max
            return jsonify({"status": "error", "message": "Invalid duration"})

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return jsonify({"status": "error", "message": "Camera not available"})

        fps = 30
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_filename = f"captured_{timestamp}.mp4"
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], video_filename)
        
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

        start_time = time.time()
        while (time.time() - start_time) < duration:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
        
        cap.release()
        out.release()

        return jsonify({
            "status": "success",
            "filename": video_filename,
            "message": f"Video captured for {duration} seconds"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Error capturing video: {str(e)}"
        }), 500

import subprocess

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded", "status": "error"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected", "status": "error"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    if filepath.lower().endswith('.webm'):
        mp4_filepath = filepath.rsplit('.', 1)[0] + '.mp4'
        try:
            subprocess.run([
                'ffmpeg', '-i', filepath, '-c:v', 'libx264', '-c:a', 'aac', '-strict', 'experimental', mp4_filepath
            ], check=True)
            os.remove(filepath)  # Remove original webm file
            filepath = mp4_filepath
        except Exception as e:
            return jsonify({
                "error": f"Video conversion failed: {str(e)}",
                "status": "error"
            }), 500

    try:
        video_output_path, csv_output_path, joint_stats, avg_success_rate = process_video(filepath)
        
        def convert_numpy_types(obj):
            if isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            return obj

        joint_stats = convert_numpy_types(joint_stats)

        return jsonify({
            "status": "success",
            "processed_video": os.path.basename(video_output_path),
            "csv_file": os.path.basename(csv_output_path),
            "joint_stats": joint_stats,
            "success_rate": avg_success_rate

        })
    except Exception as e:
        return jsonify({
            "error": f"Video processing failed: {str(e)}",
            "status": "error"
        }), 500
        
@app.route('/outputs/<filename>')
def output_file(filename):
    if filename.endswith('.mp4'):
        return send_from_directory(
            app.config['OUTPUT_FOLDER'],
            filename,
            mimetype='video/mp4',
            as_attachment=True
        )
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

import math
import json

def sanitize_for_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(i) for i in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        else:
            return obj
    else:
        return obj

@app.route('/analyze', methods=['POST'])
def analyze_data():
    try:
        data = request.get_json()
        if not data or 'csv_file' not in data:
            return jsonify({"error": "Missing required parameters", "status": "error"}), 400

        csv_path = os.path.join(app.config['OUTPUT_FOLDER'], data['csv_file'])
        if not os.path.exists(csv_path):
            return jsonify({"error": "CSV file not found", "status": "error"}), 404

        df = pd.read_csv(csv_path)
        if df.empty:
            return jsonify({"error": "CSV file is empty", "status": "error"}), 400

        joint_pattern = f"person_{data.get('person_id', 0)}_{data.get('joint_name', '')}"
        matching_columns = [col for col in df.columns if joint_pattern.lower() in col.lower()]
        
        if not matching_columns:
            return jsonify({
                "error": f"Joint data not found for pattern: {joint_pattern}",
                "available_joints": [col for col in df.columns if 'person_' in col],
                "status": "error"
            }), 404
        
        joint_key = matching_columns[0]
        angles = df[joint_key].values
        timestamps = df['timestamp'].values

        if len(angles) < 5:
            return jsonify({
                "error": "Insufficient data points for analysis",
                "status": "error"
            }), 400

        filtered_angles = angles.copy()
        filter_type = data.get('filter_type', 'none').lower()
        
        if filter_type == 'moving_average':
            window_size = min(max(data.get('window_size', 8), 5), len(angles))
            if window_size % 2 == 0:
                window_size += 1
            filtered_angles = savgol_filter(angles, window_size, 1)
            
        elif filter_type == 'gaussian':
            sigma = max(min(data.get('sigma', 3.0), 5.0), 0.1)
            filtered_angles = gaussian_filter1d(angles, sigma)

        min_prominence = max(0.1, np.nanstd(filtered_angles) * 0.8)
        prominence = max(data.get('prominence', min_prominence), min_prominence)
        
        peaks, peak_props = find_peaks(filtered_angles, prominence=prominence)
        valleys, valley_props = find_peaks(-filtered_angles, prominence=prominence)

        range_of_motion = round(float(np.max(filtered_angles) - np.min(filtered_angles)), 2)
        avg_velocity = round(float(np.mean(np.abs(np.diff(filtered_angles))) / np.mean(np.diff(timestamps))), 2)
        smoothness = round(float(1 / (np.mean(np.diff(filtered_angles, 2) ** 2 + 1e-6))), 2)

      
        visibility_cols = [col for col in df.columns if col.endswith('_visibility')]
        if visibility_cols:
            visibility_scores = df[visibility_cols].values
            visible_landmarks_per_frame = (visibility_scores > 0.5).sum(axis=1)
            total_landmarks = visibility_scores.shape[1]
            success_rate_analysis = round(float(np.mean(visible_landmarks_per_frame / total_landmarks) * 100), 2)
        else:
            success_rate_analysis = None

        plt.figure(figsize=(12, 6))
        plt.plot(timestamps, angles, 'b-', alpha=0.5, label='Raw Data')
        plt.plot(timestamps, filtered_angles, 'r-', label='Filtered Data')
        plt.plot(timestamps[peaks], filtered_angles[peaks], 'gx', label='Peaks')
        plt.plot(timestamps[valleys], filtered_angles[valleys], 'mx', label='Valleys')
        
        plt.title(f'Joint Angle Analysis: {joint_key}')
        plt.xlabel('Time (s)')
        plt.ylabel('Angle (degrees)')
        plt.legend()
        plt.grid(True)
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        plt.close()
        buf.seek(0)
        
        analysis_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_filename = f"analysis_{analysis_id}.png"
        plot_path = os.path.join(app.config['ANALYSIS_FOLDER'], plot_filename)
        with open(plot_path, 'wb') as f:
            f.write(buf.getvalue())
        
        response = {
            "status": "success",
            "joint": joint_key,
            "timestamps": timestamps.tolist(),
            "raw_angles": angles.tolist(),
            "filtered_angles": filtered_angles.tolist(),
            "peaks": peaks.tolist(),
            "valleys": valleys.tolist(),
            "analysis_plot": plot_filename,
            "metrics": {
                "peak_count": len(peaks),
                "range_of_motion": range_of_motion,
                "average_velocity": avg_velocity,
                "smoothness": smoothness,
                "min_angle": round(float(np.min(angles)), 2),
                "max_angle": round(float(np.max(angles)), 2),
                "mean_angle": round(float(np.mean(angles)), 2),
                "filter_used": filter_type,
                "prominence_used": prominence
            },
            "success_rate": success_rate_analysis
        }

        sanitized_response = sanitize_for_json(response)
        return jsonify(sanitized_response)

    except Exception as e:
        app.logger.error(f"Analysis error: {str(e)}", exc_info=True)
        return jsonify({
            "error": f"Analysis failed: {str(e)}",
            "status": "error"
        }), 500

@app.route('/analysis_results/<filename>')
def analysis_result_file(filename):
    return send_from_directory(app.config['ANALYSIS_FOLDER'], filename)

@app.route('/list_processed_videos', methods=['GET'])
def list_processed_videos():
    try:
        files = os.listdir(app.config['OUTPUT_FOLDER'])
        video_files = [f for f in files if f.endswith('.mp4')]
        return jsonify({"status": "success", "videos": video_files})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route('/list_processed_outputs', methods=['GET'])
def list_processed_outputs():
    try:
        files = os.listdir(app.config['OUTPUT_FOLDER'])
        video_files = [f for f in files if f.endswith('.mp4')]
        csv_files = [f for f in files if f.endswith('.csv')]
        return jsonify({"status": "success", "videos": video_files, "csvs": csv_files})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

def process_video(video_path):
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"processed_{timestamp}.mp4")
    out = cv2.VideoWriter(video_output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

    mp_pose = mp.solutions.pose.Pose(static_image_mode=False, min_detection_confidence=0.5)
    mp_drawing = mp.solutions.drawing_utils

    joint_connections = {
        'right_elbow': [12, 14, 16],
        'left_elbow': [11, 13, 15],
        'right_knee': [24, 26, 28],
        'left_knee': [23, 25, 27],
        'right_shoulder': [12, 14, 24],
        'left_shoulder': [11, 13, 23],
        'right_hip': [12, 24, 26],
        'left_hip': [11, 23, 25]
    }

    previous_data = {'angles': {}, 'frame_idx': 0}
    csv_data = []
    angle_change_threshold = 30
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        current_angles = {}

        for person_idx, box in enumerate(results[0].boxes):
            if hasattr(box, 'cls') and int(box.cls[0]) != 0:
                continue

            xmin, ymin, xmax, ymax = map(int, box.xyxy[0])
            cropped_img = frame[ymin:ymax, xmin:xmax]
            pose_results = mp_pose.process(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))

            if pose_results.pose_landmarks:
                success_rates = []

                landmarks = [(lm.x, lm.y) for lm in pose_results.pose_landmarks.landmark]
                # Başarı oranı hesaplama
                visibility_scores = [lm.visibility for lm in pose_results.pose_landmarks.landmark]
                visible_landmarks = sum(v > 0.5 for v in visibility_scores)
                frame_success_rate = visible_landmarks / len(visibility_scores)
                success_rates.append(frame_success_rate)

                
                person_angles = {}
                for joint_name, (a_idx, b_idx, c_idx) in joint_connections.items():
                    if (a_idx < len(landmarks) and b_idx < len(landmarks) and c_idx < len(landmarks)):
                        angle = calculate_angle(landmarks[a_idx], landmarks[b_idx], landmarks[c_idx])
                        person_angles[joint_name] = angle
                
                current_angles[person_idx] = person_angles

                mp_drawing.draw_landmarks(
                    cropped_img,
                    pose_results.pose_landmarks,
                    mp.solutions.pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
                )
            
            frame[ymin:ymax, xmin:xmax] = cropped_img

        significant_change = frame_idx == 0
        if not significant_change:
            for person_idx, angles in current_angles.items():
                if (person_idx not in previous_data['angles'] or
                    any(joint_name not in previous_data['angles'][person_idx] or
                        abs(angle - previous_data['angles'][person_idx][joint_name]) > angle_change_threshold
                        for joint_name, angle in angles.items())):
                    significant_change = True
                    break

        if significant_change:
            row = {'frame_idx': frame_idx, 'timestamp': round(frame_idx / fps, 2)}
            for person_idx, angles in current_angles.items():
                for joint_name, angle in angles.items():
                    row[f'person_{person_idx}_{joint_name}'] = angle
            csv_data.append(row)
            previous_data = {'angles': current_angles, 'frame_idx': frame_idx}

        out.write(frame)
        frame_idx += 1
        
    if success_rates:
        average_success_rate = round(float(np.mean(success_rates) * 100), 2)
    else:
        average_success_rate = 0.0

    print(f"[INFO] Ortalama Başarı Oranı: {average_success_rate}%")  # Log success rate to terminal
    
    cap.release()
    out.release()
    mp_pose.close()

    csv_output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"joint_angles_{timestamp}.csv")
    try:
        if csv_data:
            df = pd.DataFrame(csv_data)
            df.to_csv(csv_output_path, index=False)
            
            joint_stats = {
                column: {
                    'max': float(df[column].max()),""
                    'min': float(df[column].min()),
                    'mean': round(float(df[column].mean()), 2),
                    'change_count': int((df[column].diff().abs() > angle_change_threshold).sum())
                }
                for column in df.columns if column.startswith('person_')
            }
        else:
            pd.DataFrame().to_csv(csv_output_path)
            joint_stats = {}
    except Exception as e:
        print(f"CSV saving error: {str(e)}")
        joint_stats = {}

    return video_output_path, csv_output_path, joint_stats, average_success_rate

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(cosine_angle)
    
    return np.degrees(angle)

if __name__ == '__main__':
    app.run(debug=False)
