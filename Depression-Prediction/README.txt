Website : https://student-depression-analysis.streamlit.app/

DEPRESSION ANALYSIS - VS CODE SETUP

1. Extract this ZIP file.
2. Keep these files together in the same folder:
   app.py
   requirements.txt
   Decision Tree.pkl
   scaler.pkl
   columns.pkl

3. Open the extracted folder in VS Code.
4. Open Terminal > New Terminal.
5. (Recommended) Create a virtual environment:
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1

6. Install packages:
   python -m pip install -r requirements.txt

7. Run:
   python -m streamlit run app.py

8. Open the local URL shown in terminal, usually:
   http://localhost:8501

IMPORTANT:
- The code uses the exact 35 feature names saved in scaler.pkl.
- The target class mapping (0/1 to Depression/No Depression) is not present
  in the supplied files. Confirm it from the original training code.
- Some categorical reference labels are not included in the encoded feature
  names. The app labels them as reference category rather than guessing their
  real-world category names. Confirm against your original dataset.
- This is an educational demo, not a medical diagnosis.
- Only load pickle files from sources you trust.
