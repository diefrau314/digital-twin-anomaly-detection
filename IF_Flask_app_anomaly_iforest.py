#import librairies
import numpy as np
from flask import Flask, request, jsonify, render_template, flash
import pickle
from flask_mysqldb import MySQL
import pandas as pd
from datetime import datetime
import sklearn
from sklearn.metrics import confusion_matrix,classification_report
from sklearn import *
from sklearn.metrics import precision_score
from sklearn.metrics import roc_auc_score
from flask_socketio import SocketIO, emit
from random import random
from threading import Lock
import plotly.graph_objs as go
#initiate flask and mysql app
app = Flask(__name__)
mysql = MySQL()

#connect to DB
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_DATABASE_PORT'] = 3306
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'admin'
app.config['MYSQL_DB'] = 'digitaltw01'

mysql.init_app(app)
socketio = SocketIO(app, cors_allowed_origins='*')

#IA saved trained model
pipeline1 = pickle.load(open('iforest.pkl', 'rb'))
model=pickle.load(open('pipe.pkl', 'rb'))
#send query and display it in html GUI

#%%

#predict function
@app.route('/',methods=['GET','POST'])
def home ():
    '''
    For rendering results on HTML GUI
    '''
    back = request.form.get('back')
    cursor = mysql.connection.cursor()
    cursor.execute("SELECT  Diff FROM events order by NumEnr DESC LIMIT 1")
    result=cursor.fetchone()
    
    int_features = [x for x in result  ]
    
    final_features = [np.array(int_features)]
    prediction = pipeline1.predict(final_features)
    score=pipeline1.decision_function(final_features)
    output1 = round(prediction[0], 2)
    output2=round(score[0],5)
    
    now = datetime.now()
    current_time = now.strftime("%d-%m-%Y %H:%M:%S")

    cursor.execute("SELECT TimeEnr FROM events order by NumEnr DESC LIMIT 1")
    TimeEnr=cursor.fetchone()
    cursor.execute("SELECT Lieu FROM events order by NumEnr DESC LIMIT 1")
    Lieu=cursor.fetchone()
    
    cursor.execute("SELECT NumPal FROM events order by NumEnr DESC LIMIT 1")
    NumPal=cursor.fetchone()
    cursor.execute("SELECT Diff FROM events order by NumEnr DESC LIMIT 1")
    Diff=cursor.fetchone()
    cursor.execute("SELECT Type FROM events order by NumEnr DESC LIMIT 1")
    Type=cursor.fetchone() #A or D
    cursor.execute("SELECT Event FROM events order by NumEnr DESC LIMIT 1")
    Label=cursor.fetchone() #1 or -1 from DT model

    #------------------------------------------------------------------
    query="INSERT into detect (TimeEnr,Lieu,NumPal, Diff,Type,Anomaly, Score, Label, TimeDet)values(%s, %s, %s, %s, %s, %s, %s, %s, %s)"
    val=[TimeEnr,Lieu, NumPal, Diff, Type, output1, output2, Label, current_time]
    cursor.execute(query, val)
    mysql.connection.commit()
    cursor.execute("DELETE FROM events order by NumEnr DESC LIMIT 1 ")
    #-------------------------------------------------------------------
    cursor.execute("SELECT COUNT(*) FROM detect WHERE Anomaly = -1")
    sum_anomaly =cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM detect WHERE Anomaly = 1")
    sum_normal=cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM detect WHERE True_val = -1")
    correction =cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM events WHERE Event = -1")
    alarm =cursor.fetchone()[0]
    
    mysql.connection.commit()
    cursor.close()

    if output1 == 1:
        return render_template('no_alarm.html', sum_anomaly=sum_anomaly, correction=correction,alarm=alarm, sum_normal=sum_normal)  # Render the 'no_alarm.html' template for no anomaly.
    else:
        return render_template('home.html', fault_detection='Fault detection : {} \n '.format(output1) , 
                               fault_score='Fault score : {} \n '.format(output2), fault_observation='Fault observation : {} \n '.format(result), 
                               place='Place : {} \n '.format(Lieu[0]), numpal='ID Pallet : {} \n '.format(NumPal[0]), time_occ='Time : {} \n '.format(TimeEnr[0]),
                               sum_anomaly=sum_anomaly, correction=correction,alarm=alarm, sum_normal=sum_normal)

#%%

@app.route('/your_route', methods=['POST','GET'])
def your_route():
    true = request.form.get('event')
    if true=='Anomaly':
        true=-1
    elif true=='Normal':
        true=1
    # Do something with the data
    cursor = mysql.connection.cursor()
    query="UPDATE detect SET True_val= %s ORDER BY NumEnr DESC LIMIT 1"
    cursor.execute(query, [true])
    mysql.connection.commit()
    cursor.close()
    return render_template('route.html')
    
#%%
@app.route('/table', methods=['POST','GET'])
def table():   
    display = request.form.get('display')
    cursor = mysql.connection.cursor()
    cursor.execute("SELECT * from detect order by NumEnr DESC LIMIT 5")
    data=cursor.fetchall()
    df = pd.DataFrame(data=data)
    cursor.close()
    return render_template('table.html', data=data)

#%%
@app.route('/kpis', methods=['POST','GET'])
def kpis():
    try:

        true_positives = 0
        true_negatives = 0
        false_positives = 0
        false_negatives = 0
        # Initialize variables for tracking the number of correct predictions and total predictions
        
        cursor = mysql.connection.cursor()
        cursor.execute('SELECT Anomaly, Label FROM detect')
        
        table_rows =cursor.fetchall()
        
        df = pd.DataFrame(table_rows)
        df=df.fillna(1)
        col=list(df.columns)
        
        df[1] = df[1].astype(int)

        
        # Calculate true positives, false positives, and false negatives
        true_positives = ((df[1] == df[0]) & (df[1] == -1)).sum()
        false_positives = ((df[1] != df[0]) & (df[1] == 1)).sum()
        false_negatives = ((df[1] != df[0]) & (df[1] == -1)).sum()
        true_negatives= ((df[1] == df[0]) & (df[1] == 1)).sum()
        
        precision = true_positives / (true_positives + false_positives)
        recall = true_positives / (true_positives + false_negatives)
        fpr= false_positives/ (true_negatives+ false_positives)
        tnr=false_negatives/(false_negatives+true_positives)
        specificity=true_negatives/(true_negatives+false_positives)
        return render_template('kpis.html', precision='Precision : {} \n '.format(precision),
                           recall='Recall (TPR) : {} \n '.format(recall),
                           fpr='FPR  : {} \n '.format(fpr),
                           tnr='TNR: {} \n '.format(tnr),
                           specificity='Specificity: {} \n '.format(specificity),
                           tn='TN: {} \n '.format(true_negatives),
                           tp='TP: {} \n '.format(true_positives),
                           fp='FP: {} \n '.format(false_positives),
                           fn='FN: {} \n '.format(false_negatives))
    
    except Exception as e:
        flash(f"An error occurred: {str(e)}")
        return render_template('kpis.html', precision=None, recall=None)
#%%    
"""
@socketio.on('connect')
def connect():

    scores = [0.8,0.9,0.7,0.5,0.8]
    emit('metric_scores', scores)"""
    

@socketio.on('connect')
def connect():
    precision_list = []
    recall_list = []
    accuracy_list=[]
    cursor = mysql.connection.cursor()
    cursor.execute('SELECT Anomaly, Label FROM detect')
    table_rows =cursor.fetchall()
    df = pd.DataFrame(table_rows)
    df[1] = df[1].astype(int)
    df=df.fillna(1)
    df.columns= ['predicted', 'true']
    window_size = 10
    num_rows = len(df)
    
    for i in range(0, num_rows-10, window_size):
        window_df = df.iloc[i:i+window_size]
        predicted = window_df['predicted']
        ttrue = window_df['true']
    
        # Calculate true positives, false positives, and false negatives
        true_positives = ((ttrue == predicted) & (ttrue == -1)).sum()
        false_positives = ((ttrue != predicted) & (ttrue == 1)).sum()
        false_negatives = ((ttrue != predicted) & (ttrue == -1)).sum()
        true_negatives= ((ttrue == predicted) & (ttrue == 1)).sum()
        
        precision = true_positives / (true_positives + false_positives)
        recall = true_positives / (true_positives + false_negatives)
        accuracy=(true_positives+true_negatives)/(true_negatives+true_positives+false_negatives+false_positives)
        precision_list.append(precision)
        recall_list.append(recall)
        accuracy_list.append(accuracy)
    scores=accuracy_list
    emit('metric_scores', scores)
    
#%% Decorator for disconnect
@socketio.on('disconnect')
def disconnect():
    print('Client disconnected',  request.sid)
     

                            

#%%def retrain_model():
@app.route('/retrain', methods=['POST','GET'])
def retrain():    
    cursor = mysql.connection.cursor()
    cursor.execute('SELECT Diff, Label FROM detect')
    
    table_rows =cursor.fetchall()
    
    df = pd.DataFrame(table_rows)
    df[1] = df[1].astype(int)
    df=df.fillna(1)
    df.columns= ['Diff', 'Label']
    col=list(df.columns)
    X = df[['Diff']]
    y=df[['Label']]
    
    X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X,y, test_size=0.3, random_state = 21)

    model.fit(X_train)
    pred = model.predict(X_test)
    scoring=model.decision_function(X_test) 
    
    precision = metrics.precision_score(y_test,pred, average='micro')

    recall = metrics.recall_score(y_test,pred, average='micro')
    conf=confusion_matrix(y_test,pred)
    clasf=classification_report(y_test,pred)
    
    return render_template('retrain.html', precision='Precision : {} \n '.format(precision),
                       recall='Recall (TPR) : {} \n '.format(recall))

#%%
@app.route('/save', methods=['POST','GET'])
def save():
    pickle.dump(model, open("iforest.pkl","wb"))
    print('pickle done')
    
    return render_template('save.html')



#%%
@app.route('/results',methods=['POST'])
def results():

    data = request.get_json(force=True)
    prediction = pipeline1.predict([np.array(list(data.values()))])
    output = prediction[0]
    return jsonify(output)

#running on  http://127.0.0.1:5000/
if __name__ == "__main__":
    app.run(debug=True)
    socketio.run(app, debug=True)


