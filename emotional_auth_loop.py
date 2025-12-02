import cv2
from deepface import DeepFace
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import time
import subprocess
import platform


class EmotionAuthenticator:
    def __init__(self, emotion_sequence):

        self.emotion_sequence = emotion_sequence
        self.current_step = 0
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        # Маппінг емоцій на емоджі (Unicode)
        self.emotion_emoji = {
            'happy': '😊',
            'angry': '😠',
            'neutral': '😐',
            'sad': '😢',
            'surprise': '😲',
            'disgust': '🤢'
        }

        # Лічильник для стабільності розпізнавання
        self.emotion_counter = {}
        self.required_frames = 15  # Кількість кадрів для підтвердження емоції
        self.last_detection_time = time.time()
        self.detection_cooldown = 2.0  # Пауза між розпізнаваннями (секунди)

        # Завантаження шрифту для емоджі
        self.emoji_font = self.load_emoji_font()

    def load_emoji_font(self):

        font_size = 80
        font_paths = [
            # Windows
            "C:/Windows/Fonts/seguiemj.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            # Linux
            "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            # macOS
            "/System/Library/Fonts/Apple Color Emoji.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]

        for font_path in font_paths:
            try:
                return ImageFont.truetype(font_path, font_size)
            except:
                continue

        # Якщо жоден шрифт не знайдено, використовуємо базовий
        try:
            return ImageFont.truetype("arial.ttf", font_size)
        except:
            return ImageFont.load_default()

    def put_emoji_on_frame(self, frame, emoji, position):

        # Конвертація BGR -> RGB для PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        draw = ImageDraw.Draw(pil_image)

        # Малювання емоджі
        draw.text(position, emoji, font=self.emoji_font, fill=(0, 255, 255), embedded_color=True)

        # Конвертація назад RGB -> BGR для OpenCV
        frame_with_emoji = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        return frame_with_emoji

    def detect_emotion(self, frame):
        try:
            # Аналіз емоцій через DeepFace
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

            if isinstance(result, list):
                result = result[0]

            dominant_emotion = result['dominant_emotion']

            # Пропускаємо емоцію fear
            if dominant_emotion == 'fear':
                # Знаходимо наступну найбільш вірогідну емоцію
                emotions = result['emotion']
                emotions_sorted = sorted(emotions.items(), key=lambda x: x[1], reverse=True)
                for emotion, score in emotions_sorted:
                    if emotion != 'fear':
                        dominant_emotion = emotion
                        break

            return dominant_emotion
        except Exception as e:
            return None

    def check_emotion_sequence(self, detected_emotion):
        current_time = time.time()

        # Перевірка паузи між розпізнаваннями
        if current_time - self.last_detection_time < self.detection_cooldown:
            return False

        # Отримання очікуваної емоції
        expected_emotion = self.emotion_sequence[self.current_step]

        # Підрахунок кадрів з поточною емоцією
        if detected_emotion == expected_emotion:
            self.emotion_counter[expected_emotion] = self.emotion_counter.get(expected_emotion, 0) + 1

            # Якщо емоція підтверджена достатньою кількістю кадрів
            if self.emotion_counter[expected_emotion] >= self.required_frames:
                print(f"✓ Емоція '{expected_emotion}' розпізнана успішно!")
                self.current_step += 1
                self.emotion_counter = {}
                self.last_detection_time = current_time

                # Перевірка завершення послідовності
                if self.current_step >= len(self.emotion_sequence):
                    return True
        else:
            # Скидання лічильника при зміні емоції
            self.emotion_counter = {}

        return False

    def open_file_temporary(self, filepath, show_time=3):
        process = None
        system = platform.system()

        try:
            # Запуск системного додатку для відкриття файлу
            if system == "Windows":
                process = subprocess.Popen(["notepad.exe", filepath])
            elif system == "Darwin":
                process = subprocess.Popen(["open", filepath])
            else:
                process = subprocess.Popen(["xdg-open", filepath])

            print(f"Файл відкрито на {show_time} секунд...")
            time.sleep(show_time)

            # Закриття файлу по PID
            if process and system == "Windows":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)])
            elif process:
                process.terminate()

            print("Файл закрито.\n")

        except Exception as e:
            print(f"Помилка при відкритті файлу: {e}")

    def reset_authentication(self):
        """
        Скидання стану аутентифікації для нового циклу
        """
        self.current_step = 0
        self.emotion_counter = {}
        self.last_detection_time = time.time()

    def run(self):
        """
        Запуск системи аутентифікації в циклі
        """
        cap = cv2.VideoCapture(0)
        print("Система емоційної аутентифікації запущена!")
        print(f"Послідовність емоцій: {' -> '.join(self.emotion_sequence)}")
        print("Натисніть 'q' для виходу\n")

        while True:
            authenticated = False

            # Цикл аутентифікації
            while not authenticated:
                ret, frame = cap.read()
                if not ret:
                    break

                # Відображення дзеркального зображення
                frame = cv2.flip(frame, 1)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Детекція облич
                faces = self.face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(100, 100)
                )

                detected_emotion = None

                # Обробка виявлених облич
                for (x, y, w, h) in faces:
                    # Виділення області обличчя
                    face_roi = frame[y:y + h, x:x + w]

                    # Розпізнавання емоції
                    detected_emotion = self.detect_emotion(face_roi)

                    # Малювання рамки навколо обличчя
                    color = (0, 255, 0) if detected_emotion == self.emotion_sequence[self.current_step] else (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                    # Відображення розпізнаної емоції
                    if detected_emotion:
                        cv2.putText(frame, detected_emotion, (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

                # Відображення поточної необхідної емоції з емоджі
                if self.current_step < len(self.emotion_sequence):
                    expected_emotion = self.emotion_sequence[self.current_step]
                    emoji = self.emotion_emoji.get(expected_emotion, '?')

                    # Відображення інструкцій
                    instruction_text = f"Step {self.current_step + 1}/{len(self.emotion_sequence)}: show emotion"
                    cv2.putText(frame, instruction_text, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                    emotion_text = f"{expected_emotion.upper()}"
                    cv2.putText(frame, emotion_text, (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                    # Додавання емоджі на кадр через PIL
                    frame = self.put_emoji_on_frame(frame, emoji, (10, 80))

                    # Прогрес-бар
                    if detected_emotion == expected_emotion:
                        progress = self.emotion_counter.get(expected_emotion, 0)
                        bar_width = int((progress / self.required_frames) * 400)
                        cv2.rectangle(frame, (10, frame.shape[0] - 30),
                                      (10 + bar_width, frame.shape[0] - 10), (0, 255, 0), -1)
                        cv2.rectangle(frame, (10, frame.shape[0] - 30),
                                      (410, frame.shape[0] - 10), (255, 255, 255), 2)

                # Перевірка послідовності
                if detected_emotion:
                    authenticated = self.check_emotion_sequence(detected_emotion)

                    if authenticated:
                        print("\n🎉 АУТЕНТИФІКАЦІЯ УСПІШНА! 🎉")

                        # Відображення повідомлення про успіх
                        success_frame = frame.copy()
                        cv2.putText(success_frame, "ACCESS GRANTED!",
                                    (frame.shape[1] // 2 - 200, frame.shape[0] // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                        cv2.imshow('Emotion Authentication', success_frame)
                        cv2.waitKey(2000)

                # Відображення кадру
                cv2.imshow('Emotion Authentication', frame)

                # Вихід при натисканні 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return

            # Після успішної аутентифікації - відкрити файл
            cv2.destroyAllWindows()
            self.grant_access()

            # Скидання для нового циклу
            self.reset_authentication()
            print("Перезапуск аутентифікації...\n")

        cap.release()
        cv2.destroyAllWindows()

    def grant_access(self):
        """
        Надання доступу до секретного файлу
        """
        secret_file = "hint.txt"

        try:
            # Перевірка чи існує файл
            with open(secret_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except FileNotFoundError:
            # Створення секретного файлу якщо не існує
            with open(secret_file, 'w', encoding='utf-8') as f:
                f.write("🎊 Вітаємо! Ви успішно пройшли емоційну аутентифікацію!\n\n")
                f.write("Це секретне повідомлення доступне лише тим,\n")
                f.write("хто може контролювати свої емоції.\n\n")
                f.write("Секретний код: QUEST_2025_EMOTION_MASTER")

        # Відкриття файлу в Блокноті на 3 секунди
        self.open_file_temporary(secret_file, show_time=3)


# Головна функція
if __name__ == "__main__":
    # Визначення послідовності емоцій для аутентифікації
    # Можливі емоції: 'happy', 'angry', 'neutral', 'sad', 'surprise', 'disgust'
    emotion_sequence = ['happy', 'angry', 'neutral', 'sad']

    # Створення та запуск аутентифікатора
    authenticator = EmotionAuthenticator(emotion_sequence)
    authenticator.run()
