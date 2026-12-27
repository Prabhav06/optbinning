import json
from pathlib import Path
import pandas as pd
import streamlit as st

def read(name):
    return json.loads(Path(__file__).with_name(name).read_text())

st.title('Credit model validation')
real = read('german.json')
st.subheader('German Credit • five validation folds')
st.caption('Historical risk labels. Educational aggregate comparison only.')
st.dataframe(pd.DataFrame(real['metrics']).T)
st.bar_chart(pd.Series(real['mean_abs_shap_log_odds'], name='Mean absolute XGBoost SHAP'))
st.subheader('Separate simulation • time split')
lab = read('woe.json' if st.checkbox('Use weight of evidence') else 'demo.json')
choice = st.selectbox('Model', ['logistic','boosted'])
model = lab[choice]
st.metric('Test cost per case',round(model['test_cost'],4))
st.caption('Each missed default costs five units and each false alarm costs one.')
st.line_chart(pd.DataFrame(model['calibration'],columns=['Predicted','Observed']))
st.bar_chart(pd.Series(lab['psi'],name='Population stability index'))
