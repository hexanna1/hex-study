(() => {
  const beacon = document.createElement("script")
  beacon.type = "module"
  beacon.src = "https://static.cloudflareinsights.com/beacon.min.js"
  beacon.setAttribute("data-cf-beacon", '{"token": "e1156a581aca4e9bb358a3655fc3714b"}')
  document.body.append(beacon)
})()
