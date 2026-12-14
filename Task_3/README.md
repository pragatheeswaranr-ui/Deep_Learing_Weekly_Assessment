Task 3 - Classical NLP Baseline and Embeddings
Objective

To perform text preprocessing, sentiment classification using TF-IDF and explore word embeddings using GloVe.

Technologies Used
Python
Pandas
Scikit-learn
Gensim
Matplotlib
Concepts Covered
Text preprocessing
TF-IDF Vectorization
Logistic Regression
Confusion Matrix
GloVe Word Embeddings
Sentence Vectorization
Dataset

Created a synthetic dataset containing 360 customer feedback texts with three classes:

Positive
Negative
Neutral
Results
Model	Accuracy	Macro F1
TF-IDF	1.00	1.00
GloVe	1.00	1.00

Word analogy:

text
king - man + woman = queen

Execution

Install dependencies:

bash
pip install numpy pandas scikit-learn matplotlib gensim==4.3.3


Run:

bash
python nlp_baseline.py

Output
Confusion matrix saved in output folder.
Results saved in results.txt.
GloVe nearest words printed in terminal.
Conclusion

Successfully implemented sentiment classification using TF-IDF and Logistic Regression. Also explored GloVe embeddings, word similarities and sentence vectors.