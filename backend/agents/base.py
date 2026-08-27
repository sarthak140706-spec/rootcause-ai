from datetime import datetime


class BaseAgent:

    def __init__(self, name, question):

        self.name = name
        self.question = question

    def _timestamp(self):

        return datetime.now().isoformat(
            timespec="seconds"
        )

    def response(
        self,
        status,
        result=None,
        data=None,
    ):

        return {
            "name": self.name,
            "question": self.question,
            "status": status,
            "result": result,
            "data": data or {},
            "timestamp": self._timestamp(),
        }