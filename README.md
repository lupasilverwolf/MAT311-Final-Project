# MAT311-Final-Project
This is a repository for my final project in my MAT311 class. 

Hi! 
Thank you for opening this file to read me. 
My name is Grace Fandrich, my favourite colour is burgundy, my favourite country I have ever visited is Austria, and favourite movie is... 
ahem, sorry. You are not here to hear about my life story. You are here to see how you can run my project. I apologize. 

## Purpose
Anyways, this project, as I stated before, is my final project in my MAT 311 class. Here is a copy paste of what my project was. 

"Your task is to predict whether a customer will churn (i.e., discontinue their subscription) based on data collected about the customers You’ll build and evaluate machine-learning models using a dataset that simulates real-world subscription behaviour. Your predictions will be compared to a provided test set, and your performance will appear on the public leaderboard."

Yippee. 

Download this project to your computer. I have included three datasets. 

train.csv — training data with the target column Churn

test.csv — test data without the Churn column

sample_submission.csv — shows the correct submission format

You won't need to worry about the third one, that was for me. You'll only work with train.csv and test.csv. 

## Running this Repository
Run this! 
```python
conda create -n churn_predictions --file requirements.txt
conda activate churn_predictions
python main.py
```

Any required dependencies (pandas, numpy, etc.) is written in `requirements.txt`. 
It should run smoothly, although I cannot 100% promise that. (ADHD brain, sometimes I forget something random, like a # to comment out my comments.. oops.) It should give you interactive plots, perform basic EDA, train a dummy model, KNN model, logistic regression model, and decision tree model. Basically it'll follow my through process through the project, without my constant muttering of despair and the countless nights of "WhY iS mY CoDE nOT wORkINg???". You are welcome, you have been spared (for now). 

It might take a while for it to run for you. I've used KNNImputers and such in some of the code, which... takes a while. Believe me, I know. If I had a nickel for every time I have crashed out over my computer because I thought it was broken, when in reality my old little computer was faithfully chugging through the code I asked it to run... well, let's say that I could at least buy an ice cream at Ivan Hoe's. 

Anyways, I hope you enjoy my sweat, blood, and tears that I have poured into this project. Literally. This project made me cry. Which is impressive, I don't cry often. 
