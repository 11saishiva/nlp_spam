from transformers import AutoTokenizer


class TokenizerBuilder:

    def __init__(
        self,
        model_name: str,
        max_length: int,
    ):

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.max_length = max_length

    def tokenize(self, examples):

        return self.tokenizer(

            examples["message"],

            truncation=True,

            

            max_length=self.max_length,
        )