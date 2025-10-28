from tkinter import messagebox, filedialog, simpledialog
from tkinter import *
import tkinter
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.utils import to_categorical
from keras.layers import MaxPooling2D, Dense, Dropout, Activation, Flatten, Convolution2D
from keras.models import Sequential
import pickle
from sklearn.model_selection import train_test_split
import cv2
import os
from keras.callbacks import ModelCheckpoint
import webbrowser
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.naive_bayes import GaussianNB
from sklearn import svm

main = tkinter.Tk()
main.title("ADASYN")
main.geometry("1300x800")

global filename, spc_cnn, X, Y, dataset
global X_train, X_test, y_train, y_test
global accuracy, precision, recall, fscore
global labels, scaler, le1, le2, le3, le4

def uploadDataset():
    global dataset, labels
    filename = filedialog.askopenfilename(initialdir="Dataset")
    text.delete('1.0', END)
    text.insert(END, filename+" loaded\n")
    dataset = pd.read_csv(filename)
    text.insert(END, str(dataset))
    labels = np.unique(dataset['label'])
    label = dataset.groupby('label').size()
    label.plot(kind="bar")
    plt.title("NSL-KDD Attack Graph")
    plt.xlabel("Attack Name")
    plt.ylabel("Count")
    plt.show()

def preprocess():
    global dataset, X, Y, le1, le2, le3, le4
    text.delete('1.0', END)
    cols = ['protocol_type','service','flag','label']
    le1 = LabelEncoder()
    le2 = LabelEncoder()
    le3 = LabelEncoder()
    le4 = LabelEncoder()
    dataset.fillna(0, inplace=True)
    dataset[cols[0]] = pd.Series(le1.fit_transform(dataset[cols[0]].astype(str)))
    dataset[cols[1]] = pd.Series(le2.fit_transform(dataset[cols[1]].astype(str)))
    dataset[cols[2]] = pd.Series(le3.fit_transform(dataset[cols[2]].astype(str)))
    dataset[cols[3]] = pd.Series(le4.fit_transform(dataset[cols[3]].astype(str)))
    data = dataset.values
    X = data[:, 0:data.shape[1]-1]
    Y = data[:, data.shape[1]-1]
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]
    text.insert(END, "Dataset preprocessing, normalization, and shuffling completed\n\n")
    text.insert(END, str(dataset.head()))

def augmentation():
    text.delete('1.0', END)
    global X, Y
    sm = SMOTE(random_state=2)
    X, Y = sm.fit_resample(X, Y)
    unique, count = np.unique(Y, return_counts=True)
    text.insert(END, "Records in each class after applying ADASYN Augmentation\n\n")
    for i, label in enumerate(np.unique(Y)):
        text.insert(END, f"Label {label} Number of records : {count[i]}\n")
    height = count
    bars = np.unique(Y)
    y_pos = np.arange(len(bars))
    plt.bar(y_pos, height)
    plt.xticks(y_pos, bars)
    plt.title("NSL-KDD Attack Graph After ADASYN Augmentation")
    plt.xlabel("Attack Name")
    plt.ylabel("Count")
    plt.show()

def trainTestSplit():
    text.delete('1.0', END)
    global X_train, X_test, y_train, y_test
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    text.insert(END, "Total records found in dataset : "+str(X.shape[0])+"\n\n")
    text.insert(END, "Dataset Train and Test Split\n\n")
    text.insert(END, "80% records used to train Algorithms : "+str(X_train.shape[0])+"\n")
    text.insert(END, "20% records used to test Algorithms : "+str(X_test.shape[0])+"\n")

def calculateMetrics(algorithm, predict, y_test):
    a = accuracy_score(y_test, predict) * 100
    p = precision_score(y_test, predict, average='macro') * 100
    r = recall_score(y_test, predict, average='macro') * 100
    f = f1_score(y_test, predict, average='macro') * 100
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    text.insert(END, f"{algorithm} Accuracy  :  {a}\n")
    text.insert(END, f"{algorithm} Precision : {p}\n")
    text.insert(END, f"{algorithm} Recall    : {r}\n")
    text.insert(END, f"{algorithm} FScore    : {f}\n\n")
    conf_matrix = confusion_matrix(y_test, predict)
    plt.figure(figsize=(6, 6))
    sns.heatmap(conf_matrix, xticklabels=np.unique(y_test), yticklabels=np.unique(y_test), annot=True, cmap="viridis", fmt="g")
    plt.title(f"{algorithm} Confusion matrix")
    plt.ylabel('True class')
    plt.xlabel('Predicted class')
    plt.show()

def runSPCCNN():
    global X_train, X_test, y_train, y_test, spc_cnn
    global accuracy, precision, recall, fscore
    text.delete('1.0', END)
    accuracy, precision, recall, fscore = [], [], [], []
    X_train1 = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1, 1))
    X_test1 = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1, 1))
    y_train1 = to_categorical(y_train)
    y_test1 = to_categorical(y_test)
    spc_cnn = Sequential()
    spc_cnn.add(Convolution2D(32, (1, 1), input_shape=(X_train1.shape[1], X_train1.shape[2], X_train1.shape[3]), activation='relu'))
    spc_cnn.add(MaxPooling2D(pool_size=(1, 1)))
    spc_cnn.add(Convolution2D(32, (1, 1), activation='relu'))
    spc_cnn.add(MaxPooling2D(pool_size=(1, 1)))
    spc_cnn.add(Flatten())
    spc_cnn.add(Dense(units=256, activation='relu'))
    spc_cnn.add(Dense(units=y_train1.shape[1], activation='softmax'))
    spc_cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    if not os.path.exists('model'):
        os.makedirs('model')

    if not os.path.exists('model/model_weights.hdf5'):
        model_check_point = ModelCheckpoint(filepath='model/model_weights.hdf5', verbose=1, save_best_only=True)
        hist = spc_cnn.fit(X_train1, y_train1, batch_size=16, epochs=20, validation_data=(X_test1, y_test1), callbacks=[model_check_point], verbose=1)
        with open('model/history.pckl', 'wb') as f:
            pickle.dump(hist.history, f)
    else:
        spc_cnn.load_weights('model/model_weights.hdf5')

    predict = spc_cnn.predict(X_test1)
    predict = np.argmax(predict, axis=1)
    target = np.argmax(y_test1, axis=1)
    calculateMetrics("Propose ADASYN-SPC-CNN", predict, target)

def runNaiveBayes():
    global X_train, X_test, y_train, y_test
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    predict = nb.predict(X_test)
    calculateMetrics("Naive Bayes", predict, y_test)

def runSVM():
    global X_train, X_test, y_train, y_test
    svm_cls = svm.SVC()
    svm_cls.fit(X_train, y_train)
    predict = svm_cls.predict(X_test)
    calculateMetrics("SVM", predict, y_test)

def predict():
    global spc_cnn, le1, le2, le3, labels
    text.delete('1.0', END)

    filename = filedialog.askopenfilename(initialdir="Dataset")
    if not filename:
        text.insert(END, "No file selected.\n")
        return

    test_dataset = pd.read_csv(filename)
    test_dataset.fillna(0, inplace=True)

    temp = test_dataset.values.copy()  # Copy for showing results later
    try:
        test_dataset['protocol_type'] = le1.transform(test_dataset['protocol_type'].astype(str))
        test_dataset['service'] = le2.transform(test_dataset['service'].astype(str))
        test_dataset['flag'] = le3.transform(test_dataset['flag'].astype(str))
    except:
        text.insert(END, "Label encoding failed. Ensure test data has matching categories.\n")
        return

    X_test = test_dataset.values
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1, 1))

    predictions = spc_cnn.predict(X_test)
    predicted_classes = np.argmax(predictions, axis=1)

    # Show predictions in GUI
    for i in range(len(predicted_classes)):
        predicted_label = labels[predicted_classes[i]]
        text.insert(END, f"Test Data = {temp[i]} ---> Predicted As ====> {predicted_label}\n\n")

    # Saving results to CSV (can be replaced with DB insertion if needed)
    output = pd.DataFrame(temp)
    output['Predicted'] = [labels[i] for i in predicted_classes]
    output.to_csv('prediction_results.csv', index=False)
    text.insert(END, "Prediction results saved to prediction_results.csv\n")

def graph():
    global accuracy, precision, recall, fscore
    algorithms = ["Propose ADASYN-SPC-CNN", "Naive Bayes", "SVM"]
    
    # Create bar graph for accuracy
    plt.figure(figsize=(10, 6))
    plt.bar(algorithms, accuracy, color=['blue', 'green', 'red'])
    plt.xlabel("Algorithm")
    plt.ylabel("Accuracy (%)")
    plt.title("Algorithm Comparison - Accuracy")
    plt.ylim(0, 100)
    plt.savefig("accuracy_graph.png") # Save the plot as an image
    plt.close() # Close the plot to free up memory

    # Create bar graph for other metrics (optional, you can create more)
    plt.figure(figsize=(12, 7))
    x = np.arange(len(algorithms))
    width = 0.2

    fig, ax = plt.subplots()
    rects1 = ax.bar(x - width, accuracy, width, label='Accuracy')
    rects2 = ax.bar(x, precision, width, label='Precision')
    rects3 = ax.bar(x + width, recall, width, label='Recall')
    rects4 = ax.bar(x + width * 2, fscore, width, label='F-score')

    ax.set_ylabel('Score (%)')
    ax.set_title('Algorithm Comparison - All Metrics')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(algorithms)
    ax.legend()
    ax.set_ylim(0, 100)
    plt.tight_layout()
    plt.savefig("all_metrics_graph.png") # Save the plot as an image
    plt.close()

    # Generate HTML with table and image
    output = "<html><body><h2 align=center>Algorithm Performance Comparison</h2>"
    output += "<table align=center border=1><tr><th>Algorithm Name</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>FSCORE</th></tr>"
    output += f"<tr><td>Propose ADASYN-SPC-CNN</td><td>{accuracy[0]:.2f}</td><td>{precision[0]:.2f}</td><td>{recall[0]:.2f}</td><td>{fscore[0]:.2f}</td></tr>"
    output += f"<tr><td>Naive Bayes</td><td>{accuracy[1]:.2f}</td><td>{precision[1]:.2f}</td><td>{recall[1]:.2f}</td><td>{fscore[1]:.2f}</td></tr>"
    output += f"<tr><td>SVM</td><td>{accuracy[2]:.2f}</td><td>{precision[2]:.2f}</td><td>{recall[2]:.2f}</td><td>{fscore[2]:.2f}</td></tr>"
    output += "</table><br><br>"
    output += "<h3 align=center>Accuracy Comparison Graph</h3>"
    output += "<p align=center><img src='accuracy_graph.png' alt='Accuracy Graph'></p>"
    output += "<h3 align=center>All Metrics Comparison Graph</h3>"
    output += "<p align=center><img src='all_metrics_graph.png' alt='All Metrics Graph'></p>"
    output += "</body></html>"

    with open("graph.html", "w") as f:
        f.write(output)
    webbrowser.open("graph.html")


font = ('times', 13, 'bold')
title = Label(main, text='Network Intrusion Detectionin IoT Environment', anchor=W, justify=LEFT)
title.config(bg='black', fg='white', font=('times', 18, 'bold'))
title.pack(fill=X)

frame = Frame(main)
frame.pack()

btns = [
    ("Upload Dataset", uploadDataset),
    ("Preprocess Dataset", preprocess),
    ("ADASYN Augmentation", augmentation),
    ("Train & Test Split", trainTestSplit),
    ("Run CNN Algorithm", runSPCCNN),
    ("Run Naive Bayes", runNaiveBayes),
    ("Run SVM", runSVM),
    ("Predict Attack from Test Data", predict),
    ("Comparison Graph", graph),
]

for i, (label, cmd) in enumerate(btns):
    Button(frame, text=label, command=cmd, font=('times', 13, 'bold'), width=25, bg='lightgray').grid(row=i // 3, column=i % 3, padx=10, pady=5)

text = Text(main, height=30, width=130)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.pack()
main.mainloop()