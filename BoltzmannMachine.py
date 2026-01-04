#שם: אור בן גלים, ת.ז: 212925937
import numpy as np
from sklearn.datasets import load_iris


class RBM:
    def __init__(self, n_visible, n_hidden):
        self.W = np.random.normal(0, 0.1, (n_visible, n_hidden))
        self.a = np.zeros(n_visible)
        self.b = np.zeros(n_hidden)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    # אלגוריתם היסק
    def sample_hidden(self, v):
        prob = self.sigmoid(np.dot(v, self.W) + self.b)
        return (prob > np.random.rand(*prob.shape)).astype(float), prob

    def sample_visible(self, h):
        prob = self.sigmoid(np.dot(h, self.W.T) + self.a)
        return (prob > np.random.rand(*prob.shape)).astype(float), prob

    # מחשב את האנרגיה של סט נוירונים גלויים וחבויים
    def calculate_energy(self, v, h):
        # איבר המשקולות
        term_w = -np.dot(np.dot(v, self.W), h.T)
        # איברי ה-Bias
        term_a = -np.dot(self.a, v.T)
        term_b = -np.dot(self.b, h.T)
        return (term_w + term_a + term_b)[0, 0] / v.shape[0]

    def train(self, data, lr=0.1, max_epochs=1000, epsilon=1e-5):
        prev_energy = float('inf')
        current_energy = 0

        for epoch in range(max_epochs):
            # לולאה על כל שורה (פרח) בנפרד
            for i in range(data.shape[0]):
                v0 = data[i:i + 1]
                # הסקת הנוירונים החבויים
                h0_sample, h0_prob = self.sample_hidden(v0)

                # דגימה שלילית
                v1_sample, v1_prob = self.sample_visible(h0_sample)
                h1_sample, h1_prob = self.sample_hidden(v1_sample)

                # עדכון משקולות (כמו קודם)
                self.W += lr * (np.dot(v0.T, h0_prob) - np.dot(v1_prob.T, h1_prob)) / data.shape[0]
                self.a += lr * np.mean(v0 - v1_prob, axis=0)
                self.b += lr * np.mean(h0_prob - h1_prob, axis=0)

                current_energy += self.calculate_energy(v0, h0_prob)

            # חישוב אנרגיה נוכחית
            current_energy /= data.shape[0]
            delta_energy = abs(current_energy - prev_energy)

            if epoch % 50 == 0:
                print(f"Epoch {epoch}: Energy = {current_energy:.4f}, Delta = {delta_energy:.6f}")

            # תנאי עצירה
            if delta_energy < epsilon:
                print(f"Converged at epoch {epoch}. Delta energy: {delta_energy:.6f}")
                break

            prev_energy = current_energy


# טעינת הנתונים מספרייה
def get_iris_data():
    data = load_iris()
    X = data.data
    y = data.target

    # דיסקרטיזציה ל-3 רמות
    X_discrete = []
    for col in range(4):
        bins = np.percentile(X[:, col], [33, 66])
        d_col = np.digitize(X[:, col], bins)
        X_discrete.append(np.eye(3)[d_col])

    X_final = np.hstack(X_discrete)
    y_one_hot = np.eye(3)[y]
    return np.hstack([X_final, y_one_hot]), data.target_names

# היסק
def predict_species(model, sample_data, epsilon=1e-4, max_steps=100):
    # יצירת וקטור שבו המדידות מוצמדות והזן מאותחל אקראית
    v = sample_data.copy()
    v[12:] = 0.5  # אתחול ניטרלי לזן
    prev_v_prob = np.zeros_like(v)

    for _ in range(max_steps):
        h_sample, h_prob = model.sample_hidden(v)
        _, v_prob = model.sample_visible(h_sample)

        # הצמדה
        v_prob[:12] = sample_data[:12]
        # בדיקת התכנסות של המצבים
        if np.mean(np.abs(v_prob - prev_v_prob)) < epsilon:
            break

        v = v_prob
        prev_v_prob = v_prob.copy()

    return v[12:]  # מחזיר את ההסתברויות ל-3 הזנים


# טעינת הנתונים
data, species_names = get_iris_data()
n_vis = 15  # 12 מדידות + 3 זנים
n_hid = 10  # 10 נוירונים חבויים
rbm = RBM(n_vis, n_hid)

print("--- חיזוי לפני אימון ---")
random_idx = np.random.randint(0, 150)
sample = data[random_idx]
prediction_pre = predict_species(rbm, sample)
print(f"זן אמיתי: {species_names[np.argmax(sample[12:])]}")
print(f"הסתברויות מהרשת (אקראי): {prediction_pre}")
print(f"חיזוי הרשת: {species_names[np.argmax(prediction_pre)]}\n")

print("מתחיל אימון...")
rbm.train(data)
print("האימון הסתיים.\n")

print("--- חיזוי לאחר אימון ---")
prediction_post = predict_species(rbm, sample)
print(f"זן אמיתי: {species_names[np.argmax(sample[12:])]}")
print(f"הסתברויות מהרשת: {prediction_post}")
print(f"חיזוי הרשת: {species_names[np.argmax(prediction_post)]}")