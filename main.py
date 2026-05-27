import cv2
import os
import shutil
import dlib
import numpy as np
import imagehash
from PIL import Image
from scipy.spatial import distance as dist
import rawpy
import io

# Initialize dlib's face detector and shape predictor
detector = dlib.get_frontal_face_detector()
# Shape predictor file එක (shape_predictor_68_face_landmarks.dat) download කරගන්න ඕන
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat") 

# Initialize OpenCV's HOG person detector for Sports/Action
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector()) 

def eye_aspect_ratio(eye):
    # Compute the euclidean distances between the vertical eye landmarks
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    # Compute the euclidean distance between the horizontal eye landmark
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def is_blinking(shape, ear_threshold=0.2):
    # Eye indices for dlib 68-point predictor
    left_eye = np.array([(shape.part(i).x, shape.part(i).y) for i in range(42, 48)])
    right_eye = np.array([(shape.part(i).x, shape.part(i).y) for i in range(36, 42)])
    
    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    
    avg_ear = (left_ear + right_ear) / 2.0
    return avg_ear < ear_threshold, avg_ear

def is_smiling(shape, smile_threshold=0.35):
    # Calculate smile ratio (mouth width vs jaw width)
    mouth_width = dist.euclidean((shape.part(48).x, shape.part(48).y), (shape.part(54).x, shape.part(54).y))
    jaw_width = dist.euclidean((shape.part(0).x, shape.part(0).y), (shape.part(16).x, shape.part(16).y))
    smile_ratio = mouth_width / jaw_width if jaw_width > 0 else 0
    return smile_ratio > smile_threshold, smile_ratio

def is_looking_at_camera(shape):
    # Estimate head yaw by checking nose position relative to eyes
    left_eye_x = shape.part(39).x
    right_eye_x = shape.part(42).x
    nose_tip_x = shape.part(30).x
    
    dist_left = abs(nose_tip_x - left_eye_x)
    dist_right = abs(right_eye_x - nose_tip_x)
    
    ratio = dist_left / dist_right if dist_right > 0 else 0
    return 0.65 < ratio < 1.35

def get_image_hash(image):
    return imagehash.phash(image)

def process_smart_culling(source_dir):
    files = [f for f in os.listdir(source_dir) if f.lower().endswith(('.jpg', '.jpeg', '.cr2', '.nef', '.arw', '.dng'))]
    processed_data = []

    print(f"Scanning {len(files)} photos for intelligence culling...")

    for filename in files:
        path = os.path.join(source_dir, filename)
        
        pil_image = None
        if filename.lower().endswith(('.cr2', '.nef', '.arw', '.dng')):
            with rawpy.imread(path) as raw:
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        pil_image = Image.open(io.BytesIO(thumb.data))
                        img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                    else:
                        raise Exception("No JPEG thumb")
                except:
                    rgb = raw.postprocess()
                    pil_image = Image.fromarray(rgb)
                    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            img = cv2.imread(path)
            pil_image = Image.open(path)
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1. Similarity Hashing
        img_hash = get_image_hash(pil_image)
        
        # Exposure Check
        avg_brightness = np.mean(gray)
        is_exposed_well = 20 < avg_brightness < 240
        
        # 2. Sports Analytics: Body Detection, Pose, Prominence & Sharpness
        rects = detector(gray, 0)
        total_faces = len(rects)
        
        # Fast body detection for sports (resize to speed up HOG)
        scale = 0.25 # Scale down for performance
        small_gray = cv2.resize(gray, (0,0), fx=scale, fy=scale)
        bodies, _ = hog.detectMultiScale(small_gray, winStride=(8,8), padding=(8,8), scale=1.05)
        total_bodies = len(bodies)
        
        subject_detected = total_faces > 0 or total_bodies > 0
        
        blinking_count = 0
        smiling_count = 0
        looking_count = 0
        subject_areas = []
        subject_sharpness = []
        action_intensities = []
        center_distances = []
        
        img_area = gray.shape[0] * gray.shape[1]
        img_center = (gray.shape[1] / 2.0, gray.shape[0] / 2.0)
        img_diag = np.sqrt(gray.shape[0]**2 + gray.shape[1]**2)
        
        # Process Faces
        for rect in rects:
            shape = predictor(gray, rect)
            
            # Blinking check
            blinking, ear_val = is_blinking(shape)
            if blinking: blinking_count += 1
                
            # Smile check
            smiling, s_ratio = is_smiling(shape)
            if smiling: smiling_count += 1
                
            # Looking at camera check
            if is_looking_at_camera(shape): looking_count += 1
            
            # Face metrics
            w, h = rect.width(), rect.height()
            subject_areas.append((w * h) / img_area)
            
            x, y = max(0, rect.left()), max(0, rect.top())
            
            # Centering
            subject_center = (x + w/2.0, y + h/2.0)
            center_distances.append(dist.euclidean(img_center, subject_center))
            
            # Action Intensity (Faces don't show action intensity well, but we add default)
            action_intensities.append(1.0)
            
            face_roi = gray[y:y+h, x:x+w]
            if face_roi.size > 0:
                subject_sharpness.append(cv2.Laplacian(face_roi, cv2.CV_64F).var())
                
        # Process Bodies (if no faces detected, rely on bodies for sharpness/prominence)
        if total_faces == 0 and total_bodies > 0:
            for (bx, by, bw, bh) in bodies:
                x, y, w, h = int(bx/scale), int(by/scale), int(bw/scale), int(bh/scale)
                subject_areas.append((w * h) / img_area)
                
                # Centering
                subject_center = (x + w/2.0, y + h/2.0)
                center_distances.append(dist.euclidean(img_center, subject_center))
                
                # Action Intensity (Dynamic poses often stretch bounding boxes)
                aspect_ratio = w / float(h) if h > 0 else 1.0
                intensity = aspect_ratio if aspect_ratio > 1.0 else 1.0 / aspect_ratio
                action_intensities.append(intensity)
                
                body_roi = gray[y:y+h, x:x+w]
                if body_roi.size > 0:
                    subject_sharpness.append(cv2.Laplacian(body_roi, cv2.CV_64F).var())
                    
        # Ball Detection (HoughCircles)
        # Blur the image slightly to reduce noise for circle detection
        blurred_gray = cv2.GaussianBlur(gray, (9, 9), 2)
        circles = cv2.HoughCircles(blurred_gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                                   param1=50, param2=30, minRadius=10, maxRadius=100)
        has_ball = circles is not None
            
        # 3. Aggregating Scores for Sports
        if subject_sharpness:
            sharpness = np.mean(subject_sharpness)
        else:
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            
        # For sports, if no faces are visible (e.g. helmets, turned away), don't penalize blink/look ratios
        blink_ratio = blinking_count / total_faces if total_faces > 0 else 0.0
        smile_ratio = smiling_count / total_faces if total_faces > 0 else 0.0
        look_ratio = looking_count / total_faces if total_faces > 0 else 0.0
        avg_prominence = np.mean(subject_areas) if subject_areas else 0.0
        
        avg_action_intensity = np.mean(action_intensities) if action_intensities else 1.0
        avg_dist_to_center = np.mean(center_distances) if center_distances else img_diag
        # Center score: 1.0 is perfectly centered, 0.0 is edge
        center_score = 1.0 - (avg_dist_to_center / img_diag)
        
        # Legacy boolean logic for backward compatibility in folder moving
        is_blinking_bool = blink_ratio > 0
        
        processed_data.append({
            'filename': filename,
            'hash': img_hash,
            'sharpness': sharpness,
            'is_blinking': is_blinking_bool,
            'blink_ratio': blink_ratio,
            'smile_ratio': smile_ratio,
            'look_ratio': look_ratio,
            'prominence': avg_prominence,
            'action_intensity': avg_action_intensity,
            'center_score': center_score,
            'has_ball': has_ball,
            'subject_detected': subject_detected,
            'is_exposed_well': is_exposed_well
        })

    # 4. Filter Rejections and Clustering & Best Selection
    # සමාන photos group කරලා හොඳම එක තෝරමු
    final_selections = []
    duplicates = []
    rejected_no_subject = []
    rejected_exposure = []
    
    # First, separate photos based on criteria
    valid_photos = []
    for item in processed_data:
        if not item['is_exposed_well']:
            rejected_exposure.append(item)
        elif not item['subject_detected']:
            rejected_no_subject.append(item)
        else:
            valid_photos.append(item)
    
    # Simple grouping based on hash difference
    while valid_photos:
        current = valid_photos.pop(0)
        group = [current]
        
        # Look for similar photos
        others = []
        for item in valid_photos:
            if current['hash'] - item['hash'] < 10: # Similarity threshold
                group.append(item)
            else:
                others.append(item)
        valid_photos = others
        
        # Group එකෙන් හොඳම එක තෝරනවා (Advanced Sports Priority Sorting)
        # Sports Sort priority:
        # 1. Ball Detected (True > False) - Extremely high value for sports
        # 2. Highest Sharpness (Motion blur ruins action shots)
        # 3. Action Intensity (Dynamic poses)
        # 4. Centering Score (Rule of Thirds / Center)
        # 5. Best Prominence (Action is close and large in the frame)
        # 6. Least Blinking (If faces are visible)
        group.sort(key=lambda x: (x['has_ball'], x['sharpness'], x['action_intensity'], x['center_score'], x['prominence'], -x['blink_ratio']), reverse=True)
        final_selections.append(group[0])
        duplicates.extend(group[1:])

    # 5. Moving Files
    dup_dir = os.path.join(source_dir, "Duplicates")
    blink_dir = os.path.join(source_dir, "Blinked_Eyes")
    reject_subj_dir = os.path.join(source_dir, "Rejected_No_Subject")
    reject_exp_dir = os.path.join(source_dir, "Rejected_Exposure")
    
    for d in duplicates:
        target = blink_dir if d['is_blinking'] else dup_dir
        if not os.path.exists(target): os.makedirs(target)
        shutil.move(os.path.join(source_dir, d['filename']), os.path.join(target, d['filename']))

    for r in rejected_no_subject:
        if not os.path.exists(reject_subj_dir): os.makedirs(reject_subj_dir)
        shutil.move(os.path.join(source_dir, r['filename']), os.path.join(reject_subj_dir, r['filename']))
        
    for r in rejected_exposure:
        if not os.path.exists(reject_exp_dir): os.makedirs(reject_exp_dir)
        shutil.move(os.path.join(source_dir, r['filename']), os.path.join(reject_exp_dir, r['filename']))

    print(f"Done! Selected {len(final_selections)} best shots.")
    print(f"Rejected: {len(rejected_no_subject)} (No Subject), {len(rejected_exposure)} (Bad Exposure).")

# Run
process_smart_culling(r"F:\freshers\New folder")