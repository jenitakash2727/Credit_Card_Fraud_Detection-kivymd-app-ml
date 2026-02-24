from kivymd.app import MDApp
from kivymd.uix.screen import MDScreen
from kivymd.uix.button import MDRaisedButton
from kivymd.uix.label import MDLabel
from kivymd.uix.filemanager import MDFileManager
from kivymd.uix.boxlayout import MDBoxLayout
from kivymd.uix.textfield import MDTextField
from kivymd.uix.progressbar import MDProgressBar
from kivymd.uix.scrollview import MDScrollView
from kivy.uix.screenmanager import ScreenManager
from kivy.core.window import Window
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import os
from kivy.clock import Clock

class MainScreen(MDScreen):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.layout = MDBoxLayout(orientation='vertical', padding=20, spacing=15, md_bg_color=[0.95, 0.95, 0.95, 1])

        self.title_label = MDLabel(
            text="Credit Card Fraud Detection",
            halign="center",
            theme_text_color="Primary",
            font_style="H4",
            size_hint_y=None,
            height=50
        )

        self.estimators_input = MDTextField(
            hint_text="Number of Estimators (default: 100)",
            input_filter="int",
            pos_hint={'center_x': 0.5},
            size_hint_x=0.8
        )

        self.load_button = MDRaisedButton(
            text="Load CSV File",
            pos_hint={'center_x': 0.5},
            size_hint_x=0.8,
            md_bg_color=[0.2, 0.4, 0.8, 1],
            on_release=self.show_file_manager
        )

        self.train_button = MDRaisedButton(
            text="Train Model",
            pos_hint={'center_x': 0.5},
            size_hint_x=0.8,
            md_bg_color=[0.2, 0.4, 0.8, 1],
            on_release=self.train_model,
            disabled=True
        )

        self.progress_bar = MDProgressBar(
            value=0,
            size_hint_x=0.8,
            pos_hint={'center_x': 0.5}
        )

        self.status_label = MDLabel(
            text="Load a CSV file to begin",
            halign="center",
            theme_text_color="Secondary",
            size_hint_y=None,
            height=30
        )

        self.layout.add_widget(self.title_label)
        self.layout.add_widget(self.estimators_input)
        self.layout.add_widget(self.load_button)
        self.layout.add_widget(self.train_button)
        self.layout.add_widget(self.progress_bar)
        self.layout.add_widget(self.status_label)
        self.add_widget(self.layout)

        self.file_manager = MDFileManager(
            exit_manager=self.exit_manager,
            select_path=self.select_path,
            ext=['.csv']
        )

        self.df = None

    def show_file_manager(self, *args):
        self.file_manager.show(os.path.expanduser("~"))

    def exit_manager(self, *args):
        self.file_manager.close()

    def select_path(self, path):
        self.exit_manager()
        try:
            self.df = pd.read_csv(path)
            self.train_button.disabled = False
            self.status_label.text = f"Loaded: {os.path.basename(path)}"
            self.progress_bar.value = 0
        except Exception as e:
            self.status_label.text = f"Error loading file: {str(e)}"

    def train_model(self, *args):
        if self.df is None:
            self.status_label.text = "Please load a CSV file first"
            return

        self.train_button.disabled = True
        self.progress_bar.value = 10
        self.status_label.text = "Training in progress..."
        Clock.schedule_once(self._train_model, 0.1)

    def _train_model(self, dt):
        try:

            self.progress_bar.value = 20
            scaler = StandardScaler()
            self.df[['Time', 'Amount']] = scaler.fit_transform(self.df[['Time', 'Amount']])
            self.progress_bar.value = 40

            # Balance dataset
            fraud = self.df[self.df['Class'] == 1]
            genuine = self.df[self.df['Class'] == 0].sample(n=len(fraud), random_state=42)
            balanced_df = pd.concat([fraud, genuine])
            balanced_df = balanced_df.sample(frac=1, random_state=42)
            self.progress_bar.value = 60


            X = balanced_df.drop('Class', axis=1)
            y = balanced_df['Class']


            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            self.progress_bar.value = 80


            n_estimators = int(self.estimators_input.text) if self.estimators_input.text.strip() else 100
            model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
            model.fit(X_train, y_train)


            y_pred = model.predict(X_test)
            report = classification_report(y_test, y_pred)
            self.progress_bar.value = 100


            self.manager.get_screen('results').update_results(report)
            self.manager.current = 'results'
            self.train_button.disabled = False
            self.progress_bar.value = 0
            self.status_label.text = "Training complete!"
        except Exception as e:
            self.status_label.text = f"Error training model: {str(e)}"
            self.train_button.disabled = False
            self.progress_bar.value = 0

class ResultsScreen(MDScreen):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.layout = MDBoxLayout(orientation='vertical', padding=20, spacing=15, md_bg_color=[0.95, 0.95, 0.95, 1])

        self.title_label = MDLabel(
            text="Classification Results",
            halign="center",
            theme_text_color="Primary",
            font_style="H4",
            size_hint_y=None,
            height=50
        )

        self.scroll_view = MDScrollView()
        self.result_label = MDLabel(
            text="Results will appear here",
            halign="left",
            theme_text_color="Secondary",
            font_style="Body1",
            size_hint_y=None,
            text_size=(None, None)
        )
        self.result_label.bind(
            texture_size=lambda instance, value: setattr(instance, 'height', value[1] + 20)
        )
        self.scroll_view.add_widget(self.result_label)

        self.back_button = MDRaisedButton(
            text="Back to Main",
            pos_hint={'center_x': 0.5},
            size_hint_x=0.8,
            md_bg_color=[0.2, 0.4, 0.8, 1],
            on_release=self.go_back
        )

        self.layout.add_widget(self.title_label)
        self.layout.add_widget(self.scroll_view)
        self.layout.add_widget(self.back_button)
        self.add_widget(self.layout)

    def update_results(self, report):
        self.result_label.text = f"[font=Courier New]{report}[/font]"

    def go_back(self, *args):
        self.manager.current = 'main'

class FraudDetectionApp(MDApp):
    def build(self):
        self.theme_cls.primary_palette = "Blue"
        self.theme_cls.theme_style = "Light"
        self.theme_cls.primary_hue = "600"
        Window.size = (400, 600)

        sm = ScreenManager()
        sm.add_widget(MainScreen(name='main'))
        sm.add_widget(ResultsScreen(name='results'))
        return sm

if __name__ == '__main__':
    FraudDetectionApp().run()