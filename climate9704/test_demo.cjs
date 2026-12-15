// Run the same metric functions as the browser with the frozen data snapshot.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const read = name => fs.readFileSync(path.join(__dirname, '../docs', name));
const sha = crypto.createHash('sha256').update(read('Climate9704-v1.0.zip')).digest('hex');
assert.equal(sha,'b8df67bd89b0946a1af220dae24b02fcedd07ebf015d3777baada3c39be7bd67');
const program = read('app.js').toString().split('const map=')[0];
const result = vm.runInNewContext(read('data.js').toString()+'\n'+program+
  '\n[verify(),new Set(DATA.points.map(p=>p[0])).size,DATA.points.filter(p=>p[8]<0).length,DATA.history.indexOf(Math.min(...DATA.history))+1]');
assert.deepEqual(Array.from(result),[112,1941,23,84]);
console.log('Climate9704 OK: ZIP hash, 112 metrics, 1941 sites, 23 negative rain estimates, epoch 84');
