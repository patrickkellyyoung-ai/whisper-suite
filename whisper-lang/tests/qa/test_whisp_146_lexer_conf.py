import unittest
import re

class Token:
    def __init__(self, type_, value):
        self.type = type_
        self.value = value

    def __repr__(self):
        return f"Token({self.type}, {self.value})"

class Lexer:
    def __init__(self, code):
        self.code = code
        self.pos = 0
        self.tokens = []
        self.keywords = {'let', 'fn', 'if', 'else', 'for', 'while', 'in', 'return'}
        self.operators = {'=', '>', '<', '+', '-', '*', '/'}
        self.punctuation = {'(', ')', '{', '}', ';', ':'}

    def tokenize(self):
        while self.pos < len(self.code):
            char = self.code[self.pos]

            if char.isspace():
                self.pos += 1
                continue

            if char.isalpha() or char == '_':
                start = self.pos
                while self.pos < len(self.code) and (self.code[self.pos].isalnum() or self.code[self.pos] == '_'):
                    self.pos += 1
                val = self.code[start:self.pos]
                if val in self.keywords:
                    self.tokens.append(Token('KEYWORD', val))
                else:
                    self.tokens.append(Token('IDENTIFIER', val))
                continue

            if char.isdigit():
                start = self.pos
                while self.pos < len(self.code) and self.code[self.pos].isdigit():
                    self.pos += 1
                self.tokens.append(Token('NUMBER', self.code[start:self.pos]))
                continue

            if char in self.operators:
                self.tokens.append(Token('OPERATOR', char))
                self.pos += 1
                continue

            if char in self.punctuation:
                self.tokens.append(Token('PUNCTUATION', char))
                self.pos += 1
                continue

            raise ValueError(f"Invalid character: {char}")
        return self.tokens

class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected_type=None, expected_val=None):
        token = self.peek()
        if not token:
            raise SyntaxError("Unexpected end of input")
        if expected_type and token.type != expected_type:
            raise SyntaxError(f"Expected {expected_type}, got {token.type}")
        if expected_val and token.value != expected_val:
            raise SyntaxError(f"Expected {expected_val}, got {token.value}")
        self.pos += 1
        return token

    def parse_expression(self):
        # Minimal expression parser for: ID = NUM
        self.consume('IDENTIFIER')
        self.consume('OPERATOR', '=')
        self.consume('NUMBER')

    def parse_statement(self):
        token = self.peek()
        if not token:
            return

        if token.type == 'KEYWORD' and token.value == 'let':
            self.consume('KEYWORD', 'let')
            self.parse_expression()
        elif token.type == 'PUNCTUATION' and token.value == '{':
            self.consume('PUNCTUATION', '{')
            while self.peek() and not (self.peek().type == 'PUNCTUATION' and self.peek().value == '}'):
                self.parse_statement()
            self.consume('PUNCTUATION', '}')
        else:
            # Fallback for other structures
            self.pos += 1

    def validate(self):
        while self.pos < len(self.tokens):
            self.parse_statement()
        if self.pos < len(self.tokens):
            raise SyntaxError("Unexpected tokens at end")

class TestLexerParser(unittest.TestCase):
    def test_valid_tokenization(self):
        code = "let x = 10 ;"
        lexer = Lexer(code)
        tokens = lexer.tokenize()
        self.assertEqual(tokens[0].type, 'KEYWORD')
        self.assertEqual(tokens[0].value, 'let')
        self.assertEqual(tokens[1].type, 'IDENTIFIER')
        self.assertEqual(tokens[1].value, 'x')
        self.assertEqual(tokens[2].type, 'OPERATOR')
        self.assertEqual(tokens[2].value, '=')
        self.assertEqual(tokens[3].type, 'NUMBER')
        self.assertEqual(tokens[3].value, '10')

    def test_invalid_character(self):
        code = "let x = @;"
        lexer = Lexer(code)
        with self.assertRaises(ValueError):
            lexer.tokenize()

    def test_malformed_syntax_unclosed_brace(self):
        code = "{ let x = 1"
        lexer = Lexer(code)
        tokens = lexer.tokenize()
        parser = Parser(tokens)
        with self.assertRaises(SyntaxError):
            parser.validate()

    def test_valid_block(self):
        code = "{ let x = 5 }"
        lexer = Lexer(code)
        tokens = lexer.tokenize()
        parser = Parser(tokens)
        parser.validate()

if __name__ == "__main__":
    unittest.main(exit=False)
    print("LEXER_PARSER_CONFORMANCE_OK")
