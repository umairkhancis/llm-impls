import re

from tokenizer import Tokenizer

class SimpleTokenizerV2(Tokenizer):
        """Maintain a dictionary of tokens to IDs i.e. vocabulary and a dictionary of ID to token."""
        def __init__(self, vocabulary):
                self.token_to_id = vocabulary
                self.id_to_token = { id:token for token, id in vocabulary.items() }

        """Encode the given text by splitting into tokens and then ecoding them into integer IDs."""
        def encode(self, text):
                ## tokenize text
                tokenization_regex = r'([,.:;?_!"()\']|--|\s)'
                tokens = re.split(tokenization_regex, text)

                ## strip whitespaces
                tokens = [ token.strip() for token in tokens if token.strip() ]
                
                # fallback to <|unk|> token in case vocabulary does not contain the token. 
                tokens = [ token if token in self.token_to_id else "<|unk|>" for token in tokens ]

                ids = [ self.token_to_id[token] for token in tokens ]

                return ids

        """Decode the given integer ids back to the corresponding tokenized text."""
        def decode(self, ids):
                tokens = [ self.id_to_token[id] for id in ids ]
                text = ' '.join(tokens)

                ## places back the spaces before specified punctuations.
                text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)

                return text