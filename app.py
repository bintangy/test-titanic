import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_model(path):
    return joblib.load(path)


model = load_model('model/titanic_model.joblib')


embarked_map = {
    'C':'Cheerbourg',
    'Q':'Queenstown',
    'S':'Southampton'
}

result_map = {
    0:'Tidak Selamat',
    1:'Selamat'
}

st.title('Demo Model Titanic')
st.caption('ini adalah demo web interaktif by mas plugin')

Pclass = st.number_input('Pclass', 1, 4)
Gender = st.radio('Gender',['male','female'])
Age = st.number_input('Age', 1,100)
SibSp = st.number_input('SibSp',1,10)
Parch = st.number_input('Parch',1,6)
Fare = st.number_input('Fare',1,550)
Embarked = st.radio('Embarked', options=embarked_map.keys(),format_func=embarked_map.get)

tombol = st.button('Predict')

if tombol:
    data = pd.DataFrame({
        'Pclass':[Pclass],
        'Sex':[Gender],
        'Age':[Age],
        'SibSp':[SibSp],
        'Parch':[Parch],
        'Fare':[Fare],
        'Embarked':[Embarked],
    })

    pred = model.predict(data)
    result = pred[0]

    if result == 0:
        st.error(f'hasil prediksi : {result_map.get(result)}')
    else:
        st.success(f'hasil prediksi :{result_map.get(result)}')
