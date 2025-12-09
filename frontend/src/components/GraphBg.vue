<template>
  <div>
  <canvas ref="canvas" style="width:100%; height:100%; pointer-events: none;"></canvas>
  </div>
  </template>
   
  <script>
  
  export default {  
    data () {  
      return {  
        circles: [],  
        color: 'rgba(32, 10, 88, 1)',  
        lastFrameTime: 0,  
        frameTime: 1000 / 60  
      }  
    },
  
    mounted () {  
      this.setupCanvas()  
      this.createRandomCircles()  
      this.updateCanvasSize()  
      this.mainLoop()  
      window.addEventListener('resize', this.updateCanvasSize)
  
    },
  
    beforeUnmount () {  
      window.removeEventListener('resize', this.updateCanvasSize)  
    },
  
    methods: {
  
      setupCanvas () {  
        this.canvas = this.$refs.canvas  
        this.ctx = this.canvas.getContext('2d')  
      },
  
      updateCanvasSize () {  
        this.canvasWidth = this.canvas.clientWidth  
        this.canvasHeight = this.canvas.clientHeight  
        this.canvas.width = this.canvasWidth  
        this.canvas.height = this.canvasHeight  
      },
  
      createRandomCircles () {
        for (let i = 0; i < 60; i++) {
          this.circles.push({
            x: Math.random() * this.canvas.clientWidth,
            y: Math.random() * this.canvas.clientHeight,
            dx: (Math.random() - 0.5) * 1,
            dy: (Math.random() - 0.5) * 1,
            color: this.color,
            radius: Math.random() * 3 + 2
          })
  
        }
  
      },
  
      drawCircle (circle) {
        this.ctx.beginPath()
        this.ctx.arc(circle.x, circle.y, circle.radius, 0, Math.PI * 2)
        this.ctx.fillStyle = circle.color
        this.ctx.fill()
        this.ctx.closePath()
      },
  
      mainLoop (currentTime) {
        const delta = currentTime - this.lastFrameTime
        if (delta >= this.frameTime) {
          this.lastFrameTime = currentTime - (delta % this.frameTime)
          this.handle()
          requestAnimationFrame(this.mainLoop)  
        } else {  
          requestAnimationFrame(this.mainLoop)  
        }  
      },  
      handle () {  
        for (const circle of this.circles) {  
          circle.x += circle.dx  
          circle.y += circle.dy   
          if (circle.x - circle.radius < 0) {  
            circle.x = 0 + circle.radius  
            circle.dx = -circle.dx  
          }   
          if (circle.y - circle.radius < 0) {  
            circle.y = 0 + circle.radius  
            circle.dy = -circle.dy  
          }   
          if (circle.x + circle.radius > this.canvasWidth) {  
            circle.x = this.canvasWidth - circle.radius  
            circle.dx = -circle.dx  
          }   
          if (circle.y + circle.radius > this.canvasHeight) {  
            circle.y = this.canvasHeight - circle.radius  
            circle.dy = -circle.dy  
          }  
        }   
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height)   
        for (const circle of this.circles) {  
          this.drawCircle(circle)  
        }   
        for (let i = 0; i < this.circles.length; i++) {  
          for (let j = i + 1; j < this.circles.length; j++) {  
            const circle1 = this.circles[i]  
            const circle2 = this.circles[j]  
            const distance = Math.sqrt((circle1.x - circle2.x) ** 2 + (circle1.y - circle2.y) ** 2)  
            if (distance < 160) {  
              const lineWidth = 0.5 + (100 - distance) / 100 * 2  
              this.ctx.beginPath()  
              this.ctx.moveTo(circle1.x, circle1.y)  
              this.ctx.lineTo(circle2.x, circle2.y)  
              this.ctx.lineWidth = lineWidth  
              this.ctx.strokeStyle = this.color  
              this.ctx.stroke()  
              this.ctx.closePath()  
            }  
          }  
        }  
      }  
    }  
  }
  </script>
   
  <style>
  .canvas {
    background-color: transparent;
    position: absolute;
    top: 0;
  }
  </style>
  
   