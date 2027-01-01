"""
Aim: Document classification using Naive Bayes.
Course: 241AI005 Machine Learning (Aditya University, CSE) - Additional

Note on the question: it mentions using Java classes / a Java API.
This implementation uses Python + scikit-learn (MultinomialNB), which is
the direct equivalent. In Java the same task is typically done with the
Weka library (weka.classifiers.bayes.NaiveBayesMultinomial with a
StringToWordVector filter) or Apache Mahout / Smile -- the algorithm,
word-count features and evaluation metrics are identical.

Data: small hand-written corpus below, 3 classes (sports / technology /
politics), 30 documents each. MultinomialNB suits word-count features.
"""
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

documents = [
    # sports
    ("The football team won the match with a late goal", "sports"),
    ("Cricket captain scored a century in the final innings", "sports"),
    ("The tennis player won the championship in straight sets", "sports"),
    ("Olympic athlete broke the world record in sprint race", "sports"),
    ("Basketball coach praised the players after victory", "sports"),
    ("The striker scored two goals in the league match", "sports"),
    ("Swimmer won gold medal at the national championship", "sports"),
    ("The bowler took five wickets in the test match", "sports"),
    ("Marathon runners trained hard for the big race", "sports"),
    ("The hockey team defended well and won the tournament", "sports"),
    ("Boxer knocked out his opponent in the final round", "sports"),
    ("The golfer finished under par to win the trophy", "sports"),
    ("Volleyball team celebrated after winning the semifinal", "sports"),
    ("The cyclist won the stage race by a small margin", "sports"),
    ("Badminton player reached the final of the open tournament", "sports"),
    # technology
    ("The new smartphone has a faster processor and better camera", "technology"),
    ("Software engineers released an update to fix security bugs", "technology"),
    ("Artificial intelligence models can generate text and images", "technology"),
    ("The laptop battery lasts longer with the new chip design", "technology"),
    ("Cloud computing services help companies store data online", "technology"),
    ("Developers use Python to build web applications and APIs", "technology"),
    ("The robot uses sensors and machine learning to navigate", "technology"),
    ("Cybersecurity experts warned about phishing attacks on email", "technology"),
    ("The database query was optimized to improve application speed", "technology"),
    ("Electric vehicles use lithium batteries and electric motors", "technology"),
    ("The startup launched a mobile app for online payments", "technology"),
    ("Computer networks connect devices through routers and switches", "technology"),
    ("The algorithm sorts data efficiently using divide and conquer", "technology"),
    ("Virtual reality headsets create immersive digital experiences", "technology"),
    ("Programmers debug code and test software before release", "technology"),
    # politics
    ("The parliament debated the new education policy bill", "politics"),
    ("Voters elected a new mayor in the city election", "politics"),
    ("The government announced tax reforms in the annual budget", "politics"),
    ("Political parties campaigned across the state before elections", "politics"),
    ("The minister addressed the assembly on healthcare policy", "politics"),
    ("Citizens demanded transparency and accountability from leaders", "politics"),
    ("The prime minister signed a trade agreement with neighbours", "politics"),
    ("Opposition leaders criticised the government decision in parliament", "politics"),
    ("The election commission announced dates for voting", "politics"),
    ("Local council approved funds for roads and public transport", "politics"),
    ("The president addressed the nation on Independence Day", "politics"),
    ("Lawmakers passed a law to protect consumer rights", "politics"),
    ("The political rally attracted thousands of supporters", "politics"),
    ("Diplomats discussed peace and cooperation at the summit", "politics"),
    ("The governor reviewed development projects in the district", "politics"),
]

# Second set reuses domain vocabulary, as real document collections do,
# so the classifier can learn characteristic words for each class.
documents += [
    ("The football player scored a goal for his team in the match", "sports"),
    ("Cricket team won the match after the captain scored runs", "sports"),
    ("Tennis championship final was won by the young player", "sports"),
    ("Athlete won the race and broke the Olympic record", "sports"),
    ("Basketball team coach trained players for the tournament", "sports"),
    ("Football striker scored goals in the league tournament", "sports"),
    ("Swimmer won a medal in the swimming championship race", "sports"),
    ("Cricket bowler took wickets and helped team win match", "sports"),
    ("Marathon race runners reached the finish line together", "sports"),
    ("Hockey team won tournament with strong defence and goals", "sports"),
    ("Boxer won the boxing match in the last round", "sports"),
    ("Golfer won golf trophy with excellent final round", "sports"),
    ("Volleyball players won the semifinal match for their team", "sports"),
    ("Cyclist won cycling race after a fast final sprint", "sports"),
    ("Badminton player won tournament final against champion", "sports"),
    ("Smartphone processor and camera technology improves every year", "technology"),
    ("Software update fixes bugs and improves computer security", "technology"),
    ("Artificial intelligence and machine learning power smart software", "technology"),
    ("Laptop computer battery and processor performance improved", "technology"),
    ("Cloud data services store files and applications online", "technology"),
    ("Python developers build software applications and web APIs", "technology"),
    ("Robot sensors and machine learning help robots navigate", "technology"),
    ("Cybersecurity software protects email from phishing attacks", "technology"),
    ("Database software stores application data for fast query", "technology"),
    ("Electric vehicle battery technology improves driving range", "technology"),
    ("Mobile app software enables online digital payments", "technology"),
    ("Computer network routers connect devices and share data", "technology"),
    ("Algorithm efficiency improves software sorting of data", "technology"),
    ("Virtual reality technology creates digital computer worlds", "technology"),
    ("Programmers test software code before application release", "technology"),
    ("Parliament members debated government policy and bill", "politics"),
    ("Election voters chose mayor and political leaders", "politics"),
    ("Government budget announced tax and policy reforms", "politics"),
    ("Political parties seek votes in state elections", "politics"),
    ("Minister discussed healthcare policy with assembly members", "politics"),
    ("Citizens ask political leaders for government accountability", "politics"),
    ("Prime minister and government signed trade policy agreement", "politics"),
    ("Opposition party criticised government in parliament debate", "politics"),
    ("Election commission conducts voting in political elections", "politics"),
    ("Council government funds public roads and transport policy", "politics"),
    ("President and prime minister addressed nation and citizens", "politics"),
    ("Parliament lawmakers passed law and government bill", "politics"),
    ("Political supporters attended party rally before election", "politics"),
    ("Diplomats and leaders discussed government peace policy", "politics"),
    ("Governor and minister reviewed government development policy", "politics"),
]

texts = [d[0] for d in documents]
labels = [d[1] for d in documents]
print("Corpus:", len(texts), "documents | classes:", sorted(set(labels)))

# 1. Split, then convert text to word counts (fit vectorizer on train only)
X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    texts, labels, test_size=0.33, random_state=42, stratify=labels)
vec = CountVectorizer(stop_words="english")
X_train = vec.fit_transform(X_train_txt)
X_test = vec.transform(X_test_txt)
print(f"Train: {len(y_train)} | Test: {len(y_test)} | vocabulary: {len(vec.vocabulary_)} words")

# 2. Train Multinomial Naive Bayes.
#    It applies Bayes' theorem assuming words are independent given the
#    class ("naive"), with Laplace smoothing (alpha=1.0) for unseen words.
model = MultinomialNB(alpha=1.0)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 3. Evaluate: per-class precision/recall/F1 plus macro averages
print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification report (per class + macro avg):\n",
      classification_report(y_test, y_pred, zero_division=0))
print("Confusion matrix, class order:", [str(c) for c in model.classes_])
print(confusion_matrix(y_test, y_pred, labels=model.classes_))

# 4. Most indicative words per class (highest log-probability words)
print("\nTop words per class:")
words = vec.get_feature_names_out()
for i, cls in enumerate(model.classes_):
    top = model.feature_log_prob_[i].argsort()[::-1][:5]
    print(f"  {cls:12s}: {', '.join(words[top])}")

# 5. Sample predictions on unseen documents
samples = ["The team scored a goal and won the football tournament",
           "New software update improves phone battery and security",
           "Parliament passed the budget bill after a long debate"]
print("\nSample predictions:")
for text, pred in zip(samples, model.predict(vec.transform(samples))):
    print(f"  {pred:12s} <- {text!r}")
