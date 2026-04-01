# OCR_README


# Introduction

It is very common for AI videos to take the spoken words from a video
and print them as subtitles on screen. While the presence of this text
alone is a simple indicator of the likelihood of an AI produced video,
the text itself may also indicate non-human speech patterns.
Specifically, the AI may have differences from the actual audio of the
video due to a low quality AI model, but this text may contain swears or
other sensational words that are not in the audio of the video. This is
a good example of an AI video trying to draw additional viewership
through errors (intentional or not) and unexpected swears. Therefore, a
model that can simply identify the presence of on-screen text is useful
for AI detection, but the ability to accurately review this text will
further aid in the identification of AI generated content. Therefore,
developing an OCR (optical character reader) is an excellent method to
flag videos with on-screen text.

# Why Create an OCR

Cost is a major consideration when it comes to implementing an OCR. When
considering a common use case (60 second video at 60fps where every 6th
frame is captured), total cost is \$0.60 per video with AWS Rekognition
https://aws.amazon.com/rekognition/.

Tesseract is a free alternative that is relatively effective at
extracting exact text, but very accurate at identifying the presence of
text. While moderately demanding, this can be run locally in a timely
manner. Therefore, Tesseract is an excellent choice for an OCR.

# Pipeline

Please note, the initial code chunks demonstrate the individual parts of
the OCR. Following these is the full loopable model, containing the
functionality to go from mp4 to full transcript, and flag videos as
having on-screen text or not.

Necessary and Useful Packages

``` python
import cv2
from PIL import Image
import pytesseract
import numpy as np
import re
import pandas as pd
```

## Extraction of every nth frame from video file

This is integral to the text extraction, as retrieving individual frames
allows free software such as tesseract to be used. If using this model
as a binary text/no-text identifier, retrieving frames less often is
acceptable due to increasing the speed of the frame extraction.
Additionally, less space will be used due to less frames(images) being
created.

If greater text accuracy is desired, the frequency of frame capture
should be increased so that no frames with unique text are dropped.
Additionally, frequency of frame capture should also be adjusted to
match the text speed (i.e. if new text flashes on average every 10th
frame the chunk should reference 10 below instead of 15). However, this
is not the intention of this OCR module as tesseract is insufficient to
accurately collect all text consistently.

``` python
test_vid = cv2.VideoCapture(r"C:\Users\lukem\Downloads\Captain America Jumps On A grenade ｜ Captain America： The First Avenger #shorts.mp4")
#Fill out this list with mp4 format videos. These are my personal examples 

frame_start = 5 #Capturing all frames often is redundant. Adjust the number in "count - (number)" with this variable to adjust the starting frame of the video. Often, the first few frames contain no text, so starting with the 5th is a good default
frame_freq = 15 #New words often appear every 2-30 frames, depending on text speed. Therefore, adjust this variable to adjust the number in "% (number) == 0" to increase (smaller frame_freq) or decrease (larger frame_freq) frequency of frame capture

count, success = 0, True
while success:
    success, image = test_vid.read() #This pulls in a frame, but only writes it based on the criteria below
    if success:
      if (count - frame_start) % frame_freq == 0: 
        cv2.imwrite(f"frame{count}VID1.jpg", image) #Save frame to same file as code file. Adjust name and supported file types accordingly
    count += 1

test_vid.release()
```

## Load and view the default frame

Read in a single extracted frame by dropping in the unique file path.
Please note, higher resolutions will not allow you to see the full image
due to the preview resolution limitations. Please see the crop feature
below for isolating text.

``` python
img_test = cv2.imread(r"C:\Users\lukem\Desktop\GITHUBEXAMPLE\OCR-for-Movie-Data-ML-Model\TEST\frame770VID1.jpg") #Read in a single extracted frame, drop in unique file path

#Please note, higher resolutions will not allow you to see the full image due to the preview resolution limitations. Please see the crop feature below for isolating text

cv2.imshow('DEFAULT', img_test)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

## Grayscale

Convert to grayscale to help eliminate noise and isolate the text of the
video.

``` python
gray = cv2.cvtColor(img_test, cv2.COLOR_BGR2GRAY) #Convert to grayscale to help eliminate noise and isolate the text of the video

cv2.imshow('GRAYSCALE', gray)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

## Black & White

Convert grayscale to pure black or white depending on the RGB hex value.
The goal is to isolate white text and turn anything else to black.
Please increase the first number in the string to \>= the second number
to increase the sensivity to less white colors. Decreasing this number
will convert more colors to white, allowing for relatively darker
colored text to be converted to white. Of note, this will also increase
the noise of the image.

``` python
_, thresh = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY) #Convert grayscale to pure black or white depending on the RGB hex value. The goal is to isolate white text and turn anything else to black. Please increase the first number in the string to >= the second number to increase the sensivity to less white colors. Decreasing this number will convert more colors to white, allowing for relatively darker colored text to be converted to white. Of note, this will also increase the noise of the image

cv2.imshow('RGB_ADJ', thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

## Invert

This will invert the image, creating black text on a white background,
ideal for the Tesseract OCR.

``` python
image_bw = cv2.bitwise_not(thresh) #This will invert the image, creating black text on a white background, ideal for the Tesseract OCR
cv2.imshow('INVERTED', image_bw)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

## Scaling (Optional)

Scale the image with this section, useful for downscaling or upscaling
image quality. Lower scale_percent will result in faster text
extracting, but may also result in errors. Additionally, too small or
large text may not be registered by Tesseract. Consider text should be
around 30 pixels tall. The current preset worked well for 720p & 1080p
videos.

``` python
#Scale the image with this section, useful for downscaling or upscaling image quality. Lower scale_percent will result in faster text extracting, but may also result in errors. Additionally, too small or large text may not be registered by Tesseract. Consider text should be around 30 pixels tall. The current preset worked well for 720p & 1080p videos

scale_percent = 100 #Adjust here as needed
width = int(image_bw.shape[1] * scale_percent / 100)
height = int(image_bw.shape[0] * scale_percent / 100)
dim = (width, height)
resized = cv2.resize(image_bw, dim, interpolation = cv2.INTER_CUBIC)
print(resized.shape)
```

    (1920, 1080)

## Crop

Cropping the image is critical to isolating the text. Not cropping will
result in more noise and difficulty in text extraction. An additional
benefit of a greater crop is that the OCR will run faster. However, this
preset only grabs the bottom 55% of the screen, cropping an additional
30% off the sides. Any text that runs all the way to the side will be
missed. If desired, please adjust the height and width multipliers
above. However, in its current state, these presets are effective.

``` python
crop = resized[int(round(height/1.85, 0)):(height - int(round(height*.1))), int(round(width*.15,0)):(width - int(round(width*.15,0)))] #Cropping the image is critical to isolating the text. Not cropping will result in more noise and difficulty in text extraction. An additional benefit of a greater crop is that the OCR will run faster. However, this preset only grabs the bottom 55% of the screen, cropping an additional 30% off the sides. Any text that runs all the way to the side will be missed. If desired, please adjust the height and width multipliers above. However, in its current state, these presets are effective


cv2.imshow('Final Input to OCR', crop)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

## Extract Text

This code extracts the text from the image using Tesseract, storing it
as text

``` python
custom_config = r'--oem 3 --psm 6'

text = pytesseract.image_to_string(crop, config=custom_config)
print(text)
#This code extracts the text from the image using Tesseract, storing it as text
```

    Is this a test?

## Clean Text

``` python
vid_text_single1 = text.replace('\n', ' ') #Replace all new lines with a simple space

vid_text_single2 = re.sub(r'[^\w\s]', '', vid_text_single1) #Only accept words or numbers. Symbols and punctuations often are generated out of the noise of the image and lead to inflated character counts. Eliminating these helps identify if a video has text or not

vid_text_single_clean = " ".join(vid_text_single2.split()) #Eliminate whitespace
```

## Loopable OCR (Multiple Videos)

``` python
test_vid_list = [r"C:\Users\lukem\Downloads\Did You Know That In 127 HOURS？ #shorts.mp4", r"C:\Users\lukem\Downloads\Captain America Jumps On A grenade ｜ Captain America： The First Avenger #shorts.mp4",r"C:\Users\lukem\Downloads\Apocalypse Now (1979) - The Most Influential Films - Francis Ford Coppola - Marlon Brando #shorts.mp4"] #Fill out this list with mp4 format videos. These are my personal examples 

list_of_output = []

frame_start = 5 #Capturing all frames often is redundant. Adjust the number in "count - (number)" with this variable to adjust the starting frame of the video. Often, the first few frames contain no text, so starting with the 5th is a good default
frame_freq = 15 #New words often appear every 2-30 frames, depending on text speed. Therefore, adjust this variable to adjust the number in "% (number) == 0" to increase (smaller frame_freq) or decrease (larger frame_freq) frequency of frame capture

#Quick loop to gather all frame numbers
frame_number = []
frame_limit = 5000 #Increase this if needed for longer videos
for i in range(frame_limit):
  z = frame_start + frame_freq * i
  frame_number.append(z)


for vid_listed, video_name in enumerate(test_vid_list):
    test_vid = cv2.VideoCapture(video_name)



    count, success = 0, True
    while success:
        success, image = test_vid.read() #This pulls in a frame, but only writes it based on the criteria below
        if success:
            if (count - frame_start) % frame_freq == 0: 
                cv2.imwrite(f"frame{count}VID{vid_listed}.jpg", image) #Save frame to same file as code file. Adjust name and supported file types accordingly
        count += 1

    test_vid.release()


    vid_text = []
    base_ref = r"C:\Users\lukem\Desktop\GITHUBEXAMPLE\OCR-for-Movie-Data-ML-Model\TEST\frame" #Update this to your file location
    for frame in frame_number:
        try:
            ref = base_ref + f'{frame}VID{vid_listed}.jpg'
            img_test = cv2.imread(ref)
            print(type(img_test))


            gray = cv2.cvtColor(img_test, cv2.COLOR_BGR2GRAY)

            _, thresh = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY)

            image_bw = cv2.bitwise_not(thresh)

            scale_percent = 100
            width = int(image_bw.shape[1] * scale_percent / 100)
            height = int(image_bw.shape[0] * scale_percent / 100)
            dim = (width, height)
            resized = cv2.resize(image_bw, dim, interpolation = cv2.INTER_CUBIC)
            print(resized.shape)

            crop = resized[int(round(height/1.85, 0)):(height - int(round(height*.1))), int(round(width*.1,0)):(width - int(round(width*.1,0)))]

            custom_config = r'--oem 3 --psm 6' #psm 7 was ineffective

            text = pytesseract.image_to_string(crop, config=custom_config)
            vid_text.append(text)
        except Exception as e:
            break
        vid_text_single = " ".join(vid_text)


    vid_text_single1 = vid_text_single.replace('\n', ' ') #Remove \n new line formatting symbols

    vid_text_single2 = re.sub(r'[^\w\s]', '', vid_text_single1) #Remove any characters aside for alphanumeric

    vid_text_single_clean = " ".join(vid_text_single2.split()) #Remove all whitespace



    #This is key for identifying if any transcript is just noise or is actual text. This is a simple check to see if there are two or more characters total per frame scanned. 
    if len(vid_text_single_clean) < 2 * len(vid_text):
        flag = 0
    else:
        flag = 1
    #Use the following dictionary to format the output of the OCR. Please note, that additional columns can be added for further analysis
    dict_vid = {'Video_Title': video_name, #from earlier, url of video
    'Video_Transcript': vid_text_single_clean, 'Transcript_flag': flag
    }
    list_of_output.append(dict_vid)
df_vid = pd.DataFrame(list_of_output) #Save the output to a dataframe for export
```

    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'NoneType'>
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'numpy.ndarray'>
    (1920, 1080)
    <class 'NoneType'>
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'numpy.ndarray'>
    (1280, 720)
    <class 'NoneType'>

Finally, writing the output dataframe to a csv will allow for quick
analysis and make a selection of videos to send through a more advanced
OCR model.

``` python
df_vid

df_vid.to_csv('vid_text_flag.csv', index=False)
```

# Applications

This OCR is effective in identifying the presence of text in videos with
high accuracy. Of additional importance, the flag code prevents noise in
videos without text from getting flagged as having on-screen text.
Therefore, without these false positives, the OCR acts as an excellent
first filter to seperate videos based purely by on-screen text. However,
the model failed to accurately retrieve the exact text in the videos.
Additionally, due to varying text speeds, the model often duplicated the
same text due to frames not updating the text and/or frames with new
text were not picked up. Due to this, the model can not be used for any
analysis of the structure and inflection of the text to determine if it
was likely to be generated by AI. Despite this failure, this model again
can be used to filter for only videos with on-screen text. Given this
new list of on-screen text videos, these videos can then be run through
a more complex (and expensive) model such as AWS’s Rekognition to gather
more accurate on-screen text that can be analyzed for AI text
structures.
