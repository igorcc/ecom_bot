import json
import logging
import os
import re
from typing import Union

from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()

class CliBot:
    def __init__(self, model_class):
        # create logging
        logging.basicConfig(
            filename="chat_session.log", level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
            encoding="utf-8",
        )
        self.chat_model = self.init_model(model_class)
        with open('data/faq.json', 'r', encoding='utf-8') as f:
            faq = json.load(f)
        self.session_id = 'consult_123'
        self.store = {self.session_id: self.get_messages_history(self.session_id, faq)}

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", os.getenv('BASE_PROMPT')),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ])
        self.chain = self.prompt | self.chat_model
        self.chain_with_history = RunnableWithMessageHistory(
            self.chain,
            self.get_session_history,
            input_messages_key="question",
            history_messages_key="history"
        )
        with open('data/orders.json', 'r', encoding='utf-8') as f:
            self.db = json.load(f)

    def init_model(self, model_class) -> Union[BaseChatModel,None]:  # noqa
        if model_class == 'ollama':
            chat_model = ChatOllama(
                model=os.getenv('OLLAMA_MODEL'),
                base_url=os.getenv("OLLAMA_BASE_URL"),
                validate_model_on_init=True,
                temperature=0,
            )
        elif model_class == 'gpt':
            chat_model = ChatOpenAI(
                model=os.getenv('OPENAI_MODEL'),
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL", "https://api.proxyapi.ru/openai/v1"),
                temperature=0.2,
            )
        else:
            return None
        return chat_model

    def get_messages_history(self, session_id: str, messages: list) -> InMemoryChatMessageHistory:  # noqa
        imcmh = InMemoryChatMessageHistory()
        _messages = []
        for item in messages:
            _messages.append(HumanMessage(content=item["q"]))
            _messages.append(AIMessage(content=item["a"]))
        imcmh.add_messages(_messages)
        return imcmh

    def get_session_history(self, session_id: str):
        if session_id not in self.store:
            self.store[session_id] = InMemoryChatMessageHistory()
        return self.store[session_id]

    def search_in_db(self, order_id):
        result = self.db.get(order_id, None)
        if result:
            return result.get("status")
        return None

    def __call__(self):
        print(
            "Чат-бот запущен! Можете задавать вопросы. \n - Для выхода введите 'выход'.\n - Для очистки контекста введите 'сброс'.\n - Для показа контекста введите 'контекст'")
        logging.info("=== New session ===")
        while True:
            try:
                user_text = input("Вы: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nБот: Завершение работы.")
                break
            if not user_text:
                continue

            logging.info(f"User: {user_text}")
            msg = user_text.lower()
            if msg in ("выход", "стоп", "конец"):
                print("Бот: До свидания!")
                logging.info("Пользователь завершил сессию. Сессия окончена.")
                break
            if msg == 'контекст':
                print(self.store[self.session_id])
                continue

            if msg == "сброс":
                if self.session_id in self.store:
                    del self.store[self.session_id]
                print("Бот: Контекст диалога очищен.")
                logging.info("Пользователь сбросил контекст.")
                continue

            if msg.startswith('/order'):
                g = re.match(r'^/order (\d{5}).*$', msg).groups()
                if len(g)==1:
                    result = self.search_in_db(g[0])
                    if result is None:
                        print(f'Извините, но я не могу найти заказ {g[0]}')
                    else:
                        print(result)
                continue

            try:
                responce = self.chain_with_history.invoke(
                    {"question": user_text},
                    {"configurable": {"session_id": self.session_id}}  # noqa
                )
            except Exception as e:
                # Логируем и выводим ошибку, продолжаем чат
                logging.error(f"[error] {e}")
                print(f"[Ошибка] {e}")
                continue

            # Форматируем и выводим ответ
            bot_reply = responce.content.strip()
            logging.info(f"Bot: {bot_reply}")
            print(f"Бот: {bot_reply}")

if __name__ == "__main__":
    bot = CliBot(model_class='ollama')
    bot()