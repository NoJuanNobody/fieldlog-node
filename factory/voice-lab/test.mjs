import {chromium} from 'playwright'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
const browser=await chromium.launch({channel:'chrome',args:['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream']})
try{
const page=await browser.newPage()
const calls=[]
await page.route('**/*',route=>{
 if(route.request().method()==='GET')return route.fulfill({contentType:'text/html',body:readFileSync('index.html')})
 calls.push(route.request().postDataJSON())
 return route.fulfill({json:{cost:0.001,text:'Test',audio:'UklGRg=='}})
})
await page.goto('http://localhost:48723/')
await page.click('#both')
await page.waitForFunction(()=>document.querySelector('#msg').textContent.includes('costs'))
assert.deepEqual(calls[0],calls[1])
await page.click('#record')
await page.getByText("Stop recording").waitFor({timeout:5000});await page.waitForTimeout(1500)
await page.click('#record')
await page.waitForSelector('#clip:visible',{timeout:4000})
await page.click('#both')
await page.waitForFunction(()=>document.querySelector('#msg').textContent.includes('costs'))
console.log(calls.map(c=>c.audio.length));assert.equal(calls.length,4);assert.ok(calls[2].audio.length>10000);assert.deepEqual(calls[2],calls[3])
await page.selectOption('#pass','yes');await page.selectOption('#rating','4')
await page.click('#score')
assert.match(await page.innerText('#count'),/^1 /)
await page.click('#score')
await page.reload()
assert.match(await page.innerText('#count'),/^1 /)
console.log('Matched inputs, scoring, duplicate guard and persistence passed')
}finally{await browser.close()}
