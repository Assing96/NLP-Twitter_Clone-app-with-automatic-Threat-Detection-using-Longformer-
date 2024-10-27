curl -X 'POST' \
  'http://127.0.0.1:8000/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "person_name": "Assing Yang",
  "date": "2024-10-27T09:15:38.461Z",
  "message": "Im going to drop a bomb at twin towers"
}'
