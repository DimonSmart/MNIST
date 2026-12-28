using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Text;

namespace TsmGeneticAlgorihm
{
    public class TsmProblemData
    {
        public Point[] Points;

        public TsmProblemData(int points)
        {
            Points = new Point[points];
            var rnd = new Random();
            for (var i = 0; i < points; i++)
                Points[i] = new Point(rnd.Next(100), rnd.Next(100));
        }

        public TsmProblemData(IEnumerable<Point> points)
        {
            Points = points.ToArray();
        }

        public override string ToString()
        {
            var sb = new StringBuilder();
            foreach (var point in Points)
                sb.Append(point);

            return sb.ToString();
        }
    }
}