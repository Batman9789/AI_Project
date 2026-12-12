import mysql.connector

try:
    connection = mysql.connector.connect(
        host="172.24.224.1",
        user="wsl_app",
        password="Esec@123",
        database="tailoring_ai",
        port=3306
    )

    if connection.is_connected():
        print("MySQL Database Connected Successfully!")

    connection.close()

except mysql.connector.Error as error:
    print("Database Connection Failed:", error)
