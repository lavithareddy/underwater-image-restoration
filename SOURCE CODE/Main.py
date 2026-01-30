import tensorflow as tf
from PIL import Image
from tensorflow.keras.layers import *
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
import socket
import json
import base64
from collections import namedtuple
from collections import defaultdict
from io import StringIO
import imutils
from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename

main = tkinter.Tk()
main.title("SINGLE UNDERWATER IMAGE RESTORATION USING VARIATIONAL FRAMEWORK GUIDED BY IMAGING MODEL WITH NOISE")
main.geometry("1300x1200")

net = cv2.dnn.readNetFromCaffe("model1/MobileNetSSD_deploy.prototxt.txt","model1/MobileNetSSD_deploy.caffemodel")
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
	"bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
	"dog", "horse", "motorbike", "person", "pottedplant", "sheep",
	"sofa", "train", "tvmonitor"]
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))
global detectionGraph, frame

def loadModel():
    global detectionGraph
    detectionGraph = tf.Graph()
    with detectionGraph.as_default():
        od_graphDef = tf.GraphDef()
        with tf.gfile.GFile('model1/frozen_inference_graph.pb', 'rb') as file:
            serializedGraph = file.read()
            od_graphDef.ParseFromString(serializedGraph)
            tf.import_graph_def(od_graphDef, name='')

def calculateCollision(boxes,classes,scores,image_np):
    global msg
    #cv2.putText(image_np, "NORMAL!", (230, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    msg= ""
    for i, b in enumerate(boxes[0]):
        if classes[0][i] == 3 or classes[0][i] == 6 or classes[0][i] == 8:
            if scores[0][i] > 0:
                for j, c in enumerate(boxes[0]):
                    if (i != j) and (classes[0][j] == 3 or classes[0][j] == 6 or classes[0][j] == 8) and scores[0][j]> 0.5:
                        Rectangle = namedtuple('Rectangle', 'xmin ymin xmax ymax')
                        ra = Rectangle(boxes[0][i][3], boxes[0][i][2], boxes[0][i][1], boxes[0][i][3])
                        rb = Rectangle(boxes[0][j][3], boxes[0][j][2], boxes[0][j][1], boxes[0][j][3])
                        ar = rectArea(boxes[0][i][3], boxes[0][i][1],boxes[0][i][2],boxes[0][i][3])
                        col_threshold = 0.6*np.sqrt(ar)
                        dist = area(ra, rb)
                        print(str(dist)+" "+str(col_threshold))
                        if dist < 0.40:
                            msg = "Drive Slow! Other vehicles are ahead"
                            return True
                        else:
                            return False

def rectArea(xmax, ymax, xmin, ymin):
    x = np.abs(xmax-xmin)
    y = np.abs(ymax-ymin)
    return x*y

def load_image_into_numpy_array(image):
  (im_width, im_height) = image.size
  return np.array(image.getdata()).reshape((im_height, im_width, 3)).astype(np.uint8)

def area(a, b):  # returns None if rectangles don't intersect
    dx = min(a.xmax, b.xmax) - max(a.xmin, b.xmin)
    dy = min(a.ymax, b.ymax) - max(a.ymin, b.ymin)
    return dx*dy                        


def clearFog():
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM) 
    client.connect(('localhost', 2222))
    jsondata = json.dumps({"request": 'update_model'})
    message = client.send(jsondata.encode())
    data = client.recv(100)
    data = data.decode()
    return cv2.imread("test.jpg")

def detector():
    global msg
    msg = ''
    filename = filedialog.askopenfilename(initialdir="videos")
    pathlabel.config(text=filename)
    cap = cv2.VideoCapture(filename)
    with detectionGraph.as_default():
        with tf.Session(graph=detectionGraph) as sess:
            while True:
                ret, image_np = cap.read()
                cv2.imwrite("test.jpg", image_np)
                original = cv2.imread("test.jpg")
                image_np = clearFog()
                (h, w) = image_np.shape[:2]
                blob = cv2.dnn.blobFromImage(cv2.resize(image_np, (300, 300)),0.007843, (300, 300), 127.5)
                net.setInput(blob)
                detections = net.forward()
                for i in np.arange(0, detections.shape[2]):
                    confidence = detections[0, 0, i, 2]
                    if confidence > 0.2:
                        idx = int(detections[0, 0, i, 1])
                        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                        (startX, startY, endX, endY) = box.astype("int")
                        if (confidence * 100) > 50:
                            label = "{}: {:.2f}%".format(CLASSES[idx],confidence * 100)
                            cv2.putText(image_np, label, (startX, startY), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv2.LINE_AA)
                            cv2.rectangle(image_np, (startX, startY), (endX, endY),COLORS[idx], 2)
                            y = startY - 15 if startY - 15 > 15 else startY + 15
                image_np_expanded = np.expand_dims(image_np, axis=0)
                image_tensor = detectionGraph.get_tensor_by_name('image_tensor:0')
                boxes = detectionGraph.get_tensor_by_name('detection_boxes:0')
                scores = detectionGraph.get_tensor_by_name('detection_scores:0')
                classes = detectionGraph.get_tensor_by_name('detection_classes:0')
                num_detections = detectionGraph.get_tensor_by_name('num_detections:0')
                if image_np_expanded[0] is not None:
                    (boxes, scores, classes, num_detections) = sess.run([boxes, scores, classes, num_detections], feed_dict={image_tensor: image_np_expanded})
                    calculateCollision(boxes, classes, scores, image_np)
                    cv2.putText(image_np, msg, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv2.LINE_AA)
                    cv2.imshow('Original Image', original)
                    cv2.imshow('Fog Removal Image', image_np)
                    if cv2.waitKey(5) & 0xFF == ord('q'):
                        cv2.destroyAllWindows()
                        break

loadModel()

#Function to preprocess the image to detect yellow and white lanes
def preprocessing(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gblur = cv2.GaussianBlur(gray,(5,5),0)
    white_mask = cv2.threshold(gblur,200,255,cv2.THRESH_BINARY)[1]
    lower_yellow = np.array([0,100,100])
    upper_yellow = np.array([210,255,255])
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mask = cv2.bitwise_or(white_mask, yellow_mask)
    return mask

#Function that defines the polygon region of interest
def regionOfInterest(img, polygon):
    mask = np.zeros_like(img)
    x1, y1 = polygon[0]
    x2, y2 = polygon[1]
    x3, y3 = polygon[2]
    x4, y4 = polygon[3]
    m1 = (y2-y1)/(x2-x1)
    m2 = (y3-y2)/(x3-x2)
    m3 = (y4-y3)/(x4-x3)
    m4 = (y4-y1)/(x4-x1)
    b1 = y1 - m1*x1
    b2 = y2 - m2*x2
    b3 = y3 - m3*x3
    b4 = y4 - m4*x4
    
    for i in range(mask.shape[0]):
        for j in range(mask.shape[1]):
            if i>=m1*j+b1 and i>=m2*j+b2 and i>=m3*j+b3 and i<=m4*j+b4:
                mask[i][j] = 1

    masked_img = np.multiply(mask, img)
    return masked_img

#Function that warps the image
def warp(img, source_points, destination_points, destn_size):
    matrix = cv2.getPerspectiveTransform(source_points, destination_points)
    warped_img = cv2.warpPerspective(img, matrix, destn_size)
    return warped_img

#Function that unwarps the image
def unwarp(img, source_points, destination_points, source_size):
    matrix = cv2.getPerspectiveTransform(destination_points, source_points)
    unwarped_img = cv2.warpPerspective(img, matrix, source_size)
    return unwarped_img

#Function that gives the left fit and right fit curves for the lanes in birdeye's view
def fitCurve(img):
    histogram = np.sum(img[img.shape[0]//2:,:], axis=0)
    midpoint = int(histogram.shape[0]/2)
    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint
    nwindows = 50
    margin = 100
    minpix = 50
    window_height = int(img.shape[0]/nwindows)
    y, x = img.nonzero()
    leftx_current = leftx_base
    rightx_current = rightx_base
    left_lane_indices = []
    right_lane_indices = []
    
    for window in range(nwindows):
        win_y_low = img.shape[0] - (window+1)*window_height
        win_y_high = img.shape[0] - window*window_height
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        good_left_indices = ((y >= win_y_low) & (y < win_y_high) & (x >= win_xleft_low) & (x < win_xleft_high)).nonzero()[0]
        good_right_indices  = ((y >= win_y_low) & (y < win_y_high) & (x >= win_xright_low) & (x < win_xright_high)).nonzero()[0]
        left_lane_indices.append(good_left_indices)
        right_lane_indices.append(good_right_indices)
        if len(good_left_indices) > minpix:
            leftx_current = int(np.mean(x[good_left_indices]))
        if len(good_right_indices) > minpix:
            rightx_current = int(np.mean(x[good_right_indices]))
        
    left_lane_indices = np.concatenate(left_lane_indices)
    right_lane_indices = np.concatenate(right_lane_indices)
    leftx = x[left_lane_indices]
    lefty = y[left_lane_indices]
    rightx = x[right_lane_indices]
    righty = y[right_lane_indices]
    left_fit = np.polyfit(lefty, leftx, 2)
    right_fit = np.polyfit(righty, rightx, 2)

    return left_fit, right_fit

#Function that give pixel location of points through which the curves of detected lanes passes
def findPoints(img_shape, left_fit, right_fit):
    ploty = np.linspace(0, img_shape[0]-1, img_shape[0])
    left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
    right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]
    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
    return pts_left, pts_right

#Function that fills the space between the detected lane curves
def fillCurves(img_shape, pts_left, pts_right):
    pts = np.hstack((pts_left, pts_right))
    img = np.zeros((img_shape[0], img_shape[1], 3), dtype='uint8')
    cv2.fillPoly(img, np.int_([pts]), (0,0, 255))
    return img

#Function that converts a one channel image into a three channel image
def oneToThreeChannel(binary):
    img = np.zeros((binary.shape[0], binary.shape[1], 3), dtype='uint8')
    img[:,:,0] = binary
    img[:,:,1] = binary
    img[:,:,2] = binary
    return img

#Function that draws the curves of detected lanes on an image
def drawCurves(img, pts_left, pts_right):
    img = oneToThreeChannel(img)
    cv2.polylines(img, np.int32([pts_left]), isClosed=False, color=(0,0,255), thickness=10)
    cv2.polylines(img, np.int32([pts_right]), isClosed=False, color=(0,255,255), thickness=10)
    return img

#Function that concatenates various images to one image
def concatenate(img1, img2, img3, img4, img5):
    offset = 50
    img3 = setOffset(img3, offset)
    img4 = setOffset(img4, offset)
    img1 = cv2.resize(img1, (950,550), interpolation = cv2.INTER_AREA)
    img2 = cv2.resize(img2, (330,180), interpolation = cv2.INTER_AREA)
    img3 = cv2.resize(img3, (165,370), interpolation = cv2.INTER_AREA)
    img4 = cv2.resize(img4, (165,370), interpolation = cv2.INTER_AREA)
    result = np.concatenate((img3, img4), axis = 1)
    result = np.concatenate((img2, result))
    result = np.concatenate((img1, result), axis = 1)
    result = np.concatenate((result, img5), axis = 0)
    return result

#Function that outputs the radius of curvature
def radiusOfCurvature(img, left_fit, right_fit):
    y_eval = img.shape[0]/2
    left_radius = ((1 + (2*left_fit[0]*y_eval + left_fit[1])**2)**1.5) / (2*left_fit[0])
    right_radius = ((1 + (2*right_fit[0]*y_eval + right_fit[1])**2)**1.5) / (2*right_fit[0])
    avg_radius = (left_radius+right_radius)/2 
    return round(left_radius,2), round(right_radius,2), round(avg_radius,2)

#Function that outputs image containing radius value
def informationWindow(left_radius, right_radius, radius):
    window = np.zeros((170, 1280, 3), dtype='uint8')
    window[:,:,0] = 249
    window[:,:,1] = 242
    window[:,:,2] = 227
    text1 = '(1) : Detected white and yellow markings, (2) : Warped image, (3) : Curve fitting'
    window = cv2.putText(window, text1, (50,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2, cv2.LINE_AA)
    text2 = 'Left Curvature : ' + str(left_radius) + ', Right Curvature : ' + str(right_radius)
    window = cv2.putText(window, text2, (50,100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2, cv2.LINE_AA)
    text3 = 'Average Curvature : ' + str(radius)
    window = cv2.putText(window, text3, (50,150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2, cv2.LINE_AA)
    return window

#Function that predicts turn
def addTurnInfo(img, radius):
    if radius >= 10000:
        img = cv2.putText(img, 'Go Straight', (50,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)
    if radius >= 0 and radius < 10000:
        img = cv2.putText(img, 'Turn Right', (50,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)
    if radius <= 0:
        img = cv2.putText(img, 'Turn Left', (50,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)
    img = cv2.putText(img, '(1)', (1000,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2, cv2.LINE_AA)
    img = cv2.putText(img, '(2)', (1000,230), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2, cv2.LINE_AA)
    img = cv2.putText(img, '(3)', (1165,230), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2, cv2.LINE_AA)
    
    return img

#Function that adds extra blank space in front of the image
def setOffset(img, offset):
    blank = np.zeros((img.shape[0], offset, 3), dtype = 'uint8')
    img = np.concatenate((blank, img), axis = 1)
    return img

def laneDetector():
    global frame
    filename = filedialog.askopenfilename(initialdir="videos")
    pathlabel.config(text=filename)
    video = cv2.VideoCapture(filename)
    while True:
        isTrue, frame = video.read()
        if isTrue == False:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray,200,255,cv2.THRESH_BINARY)[1]
        processed_img = preprocessing(frame)
        height, width = processed_img.shape
        polygon = [(int(width*0.15), int(height*0.94)), (int(width*0.45), int(height*0.62)), (int(width*0.58), int(height*0.62)), (int(0.95*width), int(0.94*height))]
        masked_img = regionOfInterest(processed_img, polygon)
        source_points = np.float32([[int(width*0.49), int(height*0.62)], [int(width*0.58), int(height*0.62)], [int(width*0.15), int(height*0.94)], [int(0.95*width), int(0.94*height)]])
        destination_points = np.float32([[0,0], [400,0], [0, 960], [400, 960]])
        warped_img_size = (400, 960)
        warped_img_shape = (960, 400)
        warped_img = warp(masked_img, source_points, destination_points, warped_img_size)
        kernel = np.ones((11,11), np.uint8)
        opening = cv2.morphologyEx(warped_img, cv2.MORPH_CLOSE, kernel)
        left_fit, right_fit = fitCurve(opening)
        pts_left, pts_right = findPoints(warped_img_shape, left_fit, right_fit)
        fill_curves = fillCurves(warped_img_shape, pts_left, pts_right)
        unwarped_fill_curves = unwarp(fill_curves, source_points, destination_points, (width, height))
        window1 = cv2.addWeighted(frame, 1, unwarped_fill_curves, 1, 0)
        left_radius, right_radius, avg_radius = radiusOfCurvature(warped_img, left_fit, right_fit)
        window2 = oneToThreeChannel(thresh)
        window3 = oneToThreeChannel(warped_img)
        window4 = drawCurves(warped_img, pts_left, pts_right)
        window5 = informationWindow(left_radius, right_radius, avg_radius)
        result = concatenate(window1, window2, window3, window4, window5)
        result = addTurnInfo(result, avg_radius)
        cv2.imshow('Fog Removal Image', result)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            break
    

font = ('times', 16, 'bold')
title = Label(main, text='SINGLE UNDERWATER IMAGE RESTORATION USING VARIATIONAL FRAMEWORK GUIDED BY IMAGING MODEL WITH NOISE')
title.config(bg='light cyan', fg='pale violet red')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload Video & Remove Fog", command=detector)
uploadButton.place(x=50,y=100)
uploadButton.config(font=font1)

pathlabel = Label(main)
pathlabel.config(bg='light cyan', fg='pale violet red')  
pathlabel.config(font=font1)           
pathlabel.place(x=460,y=100)

laneButton = Button(main, text="Upload Video & Lane Detection", command=laneDetector)
laneButton.place(x=50,y=150)
laneButton.config(font=font1)

# ✅ New Button to process multiple images
multiButton = Button(main, text="Process Multiple Images", command=process_multiple_images)
multiButton.place(x=50, y=200)
multiButton.config(font=font1)


font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=250)
text.config(font=font1)


main.config(bg='snow3')
main.mainloop()

def process_multiple_images():
    input_folder = "SOURCE CODE/input_images"
    output_folder = "SOURCE CODE/output_images"

    # Create output folder if not exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Get all image files
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if not image_files:
        messagebox.showinfo("Info", "No images found in input_images folder.")
        return

    for file_name in image_files:
        img_path = os.path.join(input_folder, file_name)
        print(f"Processing: {img_path}")

        # Simulate saving current image for model
        cv2.imwrite("test.jpg", cv2.imread(img_path))
        restored = clearFog()

        # Save restored image
        output_path = os.path.join(output_folder, file_name)
        cv2.imwrite(output_path, restored)
        print(f"✅ Saved restored image: {output_path}")

    messagebox.showinfo("Info", f"All images processed! Check '{output_folder}' folder.")
