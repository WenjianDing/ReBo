class Node:
    def __init__(self):
        self.l = self.r = 0
        self.cnt = self.length = 0


class SegmentTree:
    def __init__(self, nums):
        n = len(nums) - 1
        self.nums = nums
        self.tr = [Node() for _ in range(n << 2)]
        self.build(1, 0, n - 1)

    def build(self, u, l, r):
        self.tr[u].l, self.tr[u].r = l, r
        if l != r:
            mid = (l + r) >> 1
            self.build(u << 1, l, mid)
            self.build(u << 1 | 1, mid + 1, r)

    def modify(self, u, l, r, k):
        if self.tr[u].l >= l and self.tr[u].r <= r:
            self.tr[u].cnt += k
        else:
            mid = (self.tr[u].l + self.tr[u].r) >> 1
            if l <= mid:
                self.modify(u << 1, l, r, k)
            if r > mid:
                self.modify(u << 1 | 1, l, r, k)
        self.pushup(u)

    def pushup(self, u):
        if self.tr[u].cnt:
            self.tr[u].length = self.nums[self.tr[u].r + 1] - \
                self.nums[self.tr[u].l]
        elif self.tr[u].l == self.tr[u].r:
            self.tr[u].length = 0
        else:
            self.tr[u].length = self.tr[u << 1].length + \
                self.tr[u << 1 | 1].length

    @property
    def length(self):
        return self.tr[1].length


class Solution:
    def rectangleArea(self, rectangles):
        segs = []
        alls = set()
        for x1, x2, y1, y2 in rectangles:
            print(x1, y1, x2, y2)
            # 矩形左侧线段
            segs.append((x1, y1, y2, 1))
            # 矩形右侧线段
            segs.append((x2, y1, y2, -1))
            # 存储所有出现过的 Y 坐标
            alls.update([y1, y2])

        segs.sort()

        # Y 坐标排序，离散化
        alls = sorted(alls)
        tree = SegmentTree(alls)
        m = {v: i for i, v in enumerate(alls)}
        ans = 0
        for i, (x, y1, y2, k) in enumerate(segs):
            if i:
                # Y 坐标被覆盖的长度 乘以 相邻横坐标之差
                ans += tree.length * (x - segs[i - 1][0])
            tree.modify(1, m[y1], m[y2] - 1, k)
        return ans


if __name__ == '__main__':
    # rectangles = [[0, 0, 2, 2], [1, 0, 2, 3], [1, 0, 3, 1]]
    #rectangles = [[0, 2, 0, 2], [1, 2, 0, 3], [1, 3, 0, 1]]
    # rectangles = [(0, 5, 0, 5), (5, 10, 0, 5), (0, 5, 5, 10)]
    rectangles = [(0, 5, 0, 5), (0, 5, 0, 5), (0, 5, 0, 5)]
    solution = Solution()
    print(solution.rectangleArea(rectangles))