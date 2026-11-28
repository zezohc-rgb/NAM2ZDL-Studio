import unittest,struct
from bank_patch import replace_bank
class BankPatchTests(unittest.TestCase):
    def setUp(self):
        self.old=bytes(7484)
        self.header=b"G3C2BANK"+struct.pack("<4I",3,1,1871,44100)+b"NT32"+bytes(36)
        self.template=b"prefix"+self.header+self.old+b"suffix"
    def test_identity(self):
        self.assertEqual(replace_bank(self.template,self.old,self.old),self.template)
    def test_replace(self):
        new=bytes([17])*7484
        self.assertEqual(replace_bank(self.template,self.old,new),b"prefix"+self.header+new+b"suffix")
    def test_mismatch(self):
        with self.assertRaises(ValueError):
            replace_bank(self.template,bytes([1])*7484,self.old)
if __name__=="__main__":
    unittest.main()
