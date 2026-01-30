import tensorflow as tf
from PIL import Image
from tensorflow.keras.layers import *
import matplotlib.pyplot as plt
import numpy as np
import cv2
import socket 
from threading import Thread 
from socketserver import ThreadingMixIn
import json
import base64

#create CNN Encoder Decoder model for noise blur remove
def generateEncoderModel(RGB):
    cnn1 = Conv2D(3,1,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(RGB)#layer 1 for spectral original images
    cnn2 = Conv2D(3,3,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(cnn1)#layer 2 for degraded images
    encoder1 = tf.concat([cnn1,cnn2],axis=-1) #concatenate both original and degraded images as input
    cnn3 = Conv2D(3,5,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(encoder1)
    encoder2 = tf.concat([cnn2,cnn3],axis=-1)#concatenate layer2 and layer3 to further filter images
    cnn4 = Conv2D(3,7,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(encoder2)
    decoder = tf.concat([cnn1,cnn2,cnn3,cnn4],axis=-1) #decoder output reconstruct new clear image
    cnn5 = Conv2D(3,3,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(decoder)
    MAX = cnn5 #max layer
    dehaze_model = ReLU(max_value=1.0)(tf.math.multiply(MAX,RGB) - MAX + 1.0) #replace pixels intensity
    return dehaze_model

running = True
def clearFog():
    RGB = tf.placeholder(shape=(None,480, 640,3),dtype=tf.float32)
    MAX = tf.placeholder(shape=(None,480, 640,3),dtype=tf.float32)
    dehaze_model = generateEncoderModel(RGB) #loading and generating model
    saver = tf.train.Saver()
    with tf.Session() as session:
        saver.restore(session,'./model/data')
        img = Image.open('test.jpg')
        img = img.resize((640, 480))
        img = np.asarray(img) / 255.0
        img = img.reshape((1,) + img.shape)
        clear_Image = session.run(dehaze_model,feed_dict={RGB:img,MAX:img})
        dehaze = clear_Image[0]
        dehaze = dehaze*255
        cv2.imwrite("test.jpg", dehaze)

def startFogServer():
    class FogModel(Thread): 
 
        def __init__(self,ip,port): 
            Thread.__init__(self) 
            self.ip = ip 
            self.port = port 
            print("Processing\n") 
 
        def run(self): 
            data = conn.recv(100)
            data = json.loads(data.decode())
            request_type = str(data.get("request"))
            if request_type == 'update_model':
                clearFog()                   
                conn.send(str('Fog Removed').encode())         
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM) 
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) 
    server.bind(('localhost', 2222))
    print("Fog Removal Started\n\n")
    while running:
        server.listen(4)
        (conn, (ip,port)) = server.accept()
        newthread = FogModel(ip,port) 
        newthread.start() 
    
def startServer():
    Thread(target=startFogServer).start()

startServer()    
