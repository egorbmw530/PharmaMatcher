import io
import unittest

from pipeline import Registry, records, wikidata_claims


class PipelineTest(unittest.TestCase):
    def test_records_across_chunks(self):
        source = '{"meta":{"note":"results"},"results":[{"text":"' + '药' * 90000 + '"},{"n":2}]}'
        rows = list(records(io.StringIO(source)))
        self.assertEqual(len(rows[0]['text']), 90000)
        self.assertEqual(rows[1], {'n': 2})

    def test_truncated_array_fails(self):
        with self.assertRaises(ValueError):
            list(records(io.StringIO('{"meta":{},"results":[{"n":1}')))

    def test_claim_rank_and_reference(self):
        active = {'rank': 'normal', 'id': 'Q1$a', 'mainsnak': {'datavalue': {'value': 'CHEMBL1'}},
                  'references': [{'hash': 'a'}]}
        deprecated = {**active, 'rank': 'deprecated', 'mainsnak': {'datavalue': {'value': 'CHEMBL2'}}}
        claims, proof = wikidata_claims({'claims': {'P592': [active, deprecated]}})
        self.assertEqual(claims['P592'], {'CHEMBL1'})
        self.assertEqual(proof[0]['references'], [{'hash': 'a'}])

    def test_group_containing_test_is_excluded(self):
        registry = Registry.__new__(Registry)
        substance = {'group_id': 'G', 'entity_type': 'molecular_substance',
                     'independent_group_verified': True, 'known_conflicts': []}
        registry.m = {'A': {**substance, 'split': 'Train'}, 'B': {**substance, 'split': 'Test'}}
        registry.group_members = {'G': ['A', 'B']}
        self.assertFalse(registry.train('A'))
        registry.m['B']['split'] = 'Train'
        self.assertTrue(registry.train('A'))
        self.assertTrue(registry.train('B'))


if __name__ == '__main__':
    unittest.main()
