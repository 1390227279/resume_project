import unittest

from evaluate_baseline import first_json_object_complete


class JsonCompletionGuardTests(unittest.TestCase):
    def test_complete_object(self):
        self.assertTrue(first_json_object_complete('{"basics":{},"work":[]}'))

    def test_unclosed_object(self):
        self.assertFalse(first_json_object_complete('{"basics":{"name":"A"}'))

    def test_braces_inside_string(self):
        self.assertTrue(first_json_object_complete('{"summary":"used {JSON} safely"}'))

    def test_markdown_prefix(self):
        self.assertTrue(first_json_object_complete('result:\n```json\n{"a":1}\n```'))


if __name__ == "__main__":
    unittest.main()
